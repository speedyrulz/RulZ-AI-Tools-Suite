#!/usr/bin/env python3
"""Reach a RulzTrainer on a vast.ai instance from this computer: read its runs, logs and probes, fetch their files,
start and stop runs. For a person at a terminal and for an AI assistant with a shell alike.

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
    python scripts/vast/rulz_remote.py --instance salad:GROUP status   # on SaladCloud: see rulz_salad.py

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
import functools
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
import zlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
STATE = Path(os.environ.get("RULZ_VAST_HOME") or Path.home() / ".rulz_vast")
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

REMOTE_DIR = "/workspace/RulzTrainer"
PYTHON = '"$(test -x /venv/main/bin/python && echo /venv/main/bin/python || echo python3)"'
AGENT_COMMANDS = {"status", "jobs", "job", "log", "probes", "config", "start", "stop", "ask", "queue", "snapshot",
                  "record", "update", "webui", "test-status", "test-stop", "file-state", "file-done", "file-fetch",
                  "fetch-state", "watchdog", "dataset-unzip", "unzip-state", "unzip-stop", "cache-pack",
                  "cache-pack-state", "cache-place", "cache-state", "proof", "drive-hash", "drive-put",
                  "drive-state"}  # rulz_agent.py's
AGENT = HERE / "rulz_agent.py"
CONFIG_SLOT = b'SENT_CONFIG = ""'  # rulz_agent.py without a local config; agent_program says it before the program
SSH_FAILED = 255  # ssh's own exit status: it could not connect, or the connection dropped
TIMED_OUT = 124  # the exit status Remote.run reports for a call that got no answer in its timeout (as timeout(1))
# rulztrainer/livereq.py's: a Save now or Sample now that may or may not have got there
NO_ANSWER = "No answer came back: it may have arrived. Look for the new file before asking again."
SHORT_CALL_TIMEOUT = 120  # seconds for a snapshot, status or stop: ssh alive but hung must not wait for ever
FEED_STALL = 900  # seconds in which ssh takes nothing more of what Remote.feed() has for it (a dead line ends in 2 min)
SHORT_COMMANDS = {"status", "jobs", "job", "log", "probes", "config", "stop", "ask", "queue", "snapshot", "record",
                  "webui", "files", "poll", "test-status", "test-stop", "file-state", "file-fetch", "fetch-state",
                  "watchdog", "dataset-unzip", "unzip-state", "unzip-stop", "cache-pack", "cache-pack-state",
                  "cache-state", "drive-put", "drive-state"}  # agent commands that only read or touch a file
# (file-done, cache-place, proof and drive-hash hash: no limit;
# dataset-unzip only starts its detached child; unzip-stop waits 20 s at most)
SYNC_PATHS = ("rulztrainer", "webui.py", "scripts", "requirements.txt")  # what a run needs of the code
VASTAI_TIMEOUT = 120  # seconds for one vastai CLI call: a hung API request must not hold up every look after it
UPLOAD_MARK = ".rulz_upload"  # in a dataset sent by rulz_fleet.py: dataset_digest() of what was sent


class Unreachable(Exception):
    """No instance, or no way in."""


class Moved(Unreachable):
    """SaladCloud put the group on another machine or disk: what the old one held is gone."""


BILLS = "This SaladCloud group bills until you stop it in the Portal, also when no run is left on it."
MOVED = ("SaladCloud has moved this group to another machine, with an empty disk: what the old one held (runs, datasets, "
         "models) is gone. The next call uses the new machine.")


def moved(before: dict, now: dict) -> bool:
    """Another disk than before? A vast.ai instance never has one: it would have another id."""
    return is_salad(now["id"]) and before.get("disk") != now.get("disk")


def is_salad(instance) -> bool:
    """A SaladCloud id (rulz_ids.SALAD); vast.ai's are whole numbers."""
    return isinstance(instance, str) and instance.startswith("salad:")


def salad():
    """rulz_salad.py: loaded only for a SaladCloud id, so nothing changes for vast.ai."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import rulz_salad

    return rulz_salad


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


def is_rulztrainer(inst: dict) -> bool:
    """Rented from a RulzTrainer template (its portal entry or repo variables) or from the image the Dockerfile builds."""
    marks = json.dumps(inst.get("extra_env") or "") + str(inst.get("image_uuid") or "")
    return "rulztrainer" in marks.lower() or "RULZ_" in marks


# RulZ Music Trainer's instances, which this app never adopts or picks. The same two values as LABEL_PREFIX and
# ENV_PREFIX in apps/rulz-music-trainer/scripts/vast/music_identity.py (not imported: the apps stay apart).
MUSIC_LABEL_PREFIX = "rulz-music-"
MUSIC_ENV_PREFIX = "RULZMUSIC_"


def is_music_trainer(inst: dict) -> bool:
    """An instance of RulZ Music Trainer: its label starts "rulz-music-" or one of its env names starts "RULZMUSIC_"."""
    if str(inst.get("label") or "").startswith(MUSIC_LABEL_PREFIX):
        return True
    env = inst.get("extra_env")
    if isinstance(env, dict):
        names = [str(k) for k in env]
    elif isinstance(env, list):
        names = [str(e[0]) if isinstance(e, (list, tuple)) and e else str(e) for e in env]
    else:  # vast's text form: "-e NAME=value -p ..."
        return MUSIC_ENV_PREFIX in str(env or "")
    return any(n.startswith(MUSIC_ENV_PREFIX) for n in names)


def pick_instance(instances: list[dict], wanted: int | None = None) -> dict:
    """The instance to use: the one named, else the only running RulzTrainer instance, else the only running one."""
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
    ours = [i for i in running if not is_music_trainer(i)]  # never a Music Trainer instance, not even as the only one
    if not ours:
        states = ", ".join(f"{i.get('id')}: {i.get('actual_status')}" for i in instances)
        raise Unreachable(f"No running RulZ AI Trainer instance ({states}).")
    pool = [i for i in ours if is_rulztrainer(i)] or ours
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
    if is_salad(conn["id"]):
        return salad().ssh_command(conn, key, batch)
    STATE.mkdir(parents=True, exist_ok=True)
    known = (STATE / f"known_hosts_{conn['id']}").as_posix()
    cmd = ["ssh", "-p", str(conn["port"]), "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
           "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR", "-o", "StrictHostKeyChecking=accept-new",
           "-o", f"UserKnownHostsFile={known}"]
    if batch:
        cmd += ["-o", "BatchMode=yes"]
    if key or os.environ.get("RULZ_VAST_KEY"):
        cmd += ["-i", key or os.environ["RULZ_VAST_KEY"]]
    return cmd + [f"root@{conn['host']}"]


def reachable(conn: dict, key: str | None) -> bool:
    try:
        done = subprocess.run(ssh_command(conn, key) + ["echo rulz-ok"], capture_output=True, text=True, timeout=30,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0 and "rulz-ok" in done.stdout


def find_connection(wanted: int | str | None, key: str | None, remember: bool = True) -> dict:
    """Ask vast for the instance, try its routes, remember the one that works (remember=False only returns it:
    rulz_fleet.py keeps a route per instance of its own). A SaladCloud id (always named, never picked) goes to
    rulz_salad.py."""
    if is_salad(wanted):
        try:
            conn = salad().find_connection(wanted, key)
        except salad().SaladError as e:
            raise Unreachable(str(e)) from e
        if remember:
            salad().save_connection(conn)
        return conn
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


def saved_connection(wanted: int | str | None) -> dict | None:
    if is_salad(wanted):
        return salad().saved_connection(wanted)
    try:
        conn = json.loads(CONNECTION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return conn if wanted in (None, conn.get("id")) else None


@functools.lru_cache(maxsize=1)
def _packed_agent(path: Path, stamp: tuple) -> bytes:
    """rulz_agent.py without its CONFIG_SLOT, compressed and as base64: kept while the file is the same (stamp)."""
    source = path.read_bytes()
    if CONFIG_SLOT not in source:
        raise RuntimeError("rulz_agent.py has no place for a config")
    return base64.b64encode(zlib.compress(source.replace(CONFIG_SLOT, b"", 1), 9))


def agent_program(config: bytes | None = None) -> bytes:
    """rulz_agent.py as it is piped to `python3 -` on the instance, with a local config: a short program that unpacks
    the agent and runs it in its own place. It goes along with every call, a look every 20 seconds included, so it goes
    packed: 0.09 MB instead of 0.23. It is a text for the same `python3 -`, not raw bytes for a `python3 -c "..."`:
    the command line, which each ssh for Windows quotes in its own way, stays as it was. A config can't go on the
    command line: Git for Windows' ssh cuts a command at about 8190 characters, with no error and exit status 0."""
    st = AGENT.stat()
    return b'import base64,zlib\nSENT_CONFIG = "%b"\nexec(zlib.decompress(base64.b64decode("%b")))\n' % (
        base64.b64encode(config or b""), _packed_agent(AGENT, (st.st_mtime_ns, st.st_size)))


class Remote:
    """One instance over ssh. The route is remembered between calls, so a call costs one ssh connection and no vast
    API request; when the instance has gone or moved, the first failure looks it up again."""

    def __init__(self, instance: int | str | None, key: str | None, folder: str, conn: dict | None = None,
                 remember: bool = True):
        self.instance, self.key, self.folder, self.remember = instance, key, folder, remember
        self.conn = conn or (saved_connection(instance) if remember else None) \
            or self._find()

    def _find(self) -> dict:
        return find_connection(self.instance, self.key, self.remember)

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
                if is_salad(self.conn["id"]):  # (its ssh has another one inside)
                    return salad().run_with_files(self.command(shell, in_folder), data, timeout)
                return subprocess.run(self.command(shell, in_folder), input=data, capture_output=True,
                                      stdin=subprocess.DEVNULL if data is None else None, timeout=timeout)
            except subprocess.TimeoutExpired:
                return subprocess.CompletedProcess(self.command(shell, in_folder), TIMED_OUT, b"",
                                                   f"ssh gave no answer within {timeout:g} s".encode())

        done = once()
        if done.returncode == SSH_FAILED and retry:
            now = self._find()
            if moved(self.conn, now):  # (and it stays with the old one: whoever goes on with this Remote is refused again)
                raise Moved(MOVED)
            self.conn = now
            done = once()
        return done

    def feed(self, shell: str, blocks, tick, stall: float = FEED_STALL) -> int:
        """The command over ssh, once, with the bytes of `blocks` (a generator) as its stdin while they are read: one
        connection for a file of any size, and never all of it in memory. Its exit status; TIMED_OUT when ssh took
        nothing for `stall` seconds. tick() is called about twice a second, in this thread; an error of it, or of
        blocks (read in another thread), ends ssh and is raised here. What got there by then stays there."""
        proc = subprocess.Popen(self.command(shell), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        moved, failed = [time.monotonic()], []

        def write():
            try:
                for block in blocks:
                    try:
                        proc.stdin.write(block)
                    except OSError:  # ssh has ended: its exit status is the answer
                        return
                    moved[0] = time.monotonic()
            except BaseException as e:  # noqa: BLE001  (raised below, in the caller's thread)
                failed.append(e)
                proc.kill()  # (before the pipe closes, which would look like the end of the file)
            finally:
                blocks.close()  # (its file)
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        writer = threading.Thread(target=write, name="ssh-feed", daemon=True)
        writer.start()
        code = None
        try:
            while code is None:
                try:
                    code = proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    tick()
                    if time.monotonic() - moved[0] > stall:
                        code = TIMED_OUT
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            writer.join(timeout=10)
        if failed:
            raise failed[0]
        return code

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
    before = saved_connection(args.instance) if is_salad(args.instance) else None
    while True:
        try:
            conn = find_connection(args.instance, args.key)
            if before and moved(before, conn):
                print(f"[moved] {MOVED}", file=sys.stderr)
                before = conn
            installed = subprocess.run(ssh_command(conn, args.key) + [f"test -f {shlex.quote(args.dir)}/webui.py"],
                                       capture_output=True, stdin=subprocess.DEVNULL).returncode == 0
            if installed:
                break
            problem = f"Instance {conn['id']} is up but {args.dir} has no RulZ AI Trainer yet (first boot takes 3-5 minutes)."
        except Unreachable as e:
            problem = str(e)
        if time.time() >= deadline:
            print(problem, file=sys.stderr)
            return 3
        print(f"[waiting] {problem}", file=sys.stderr, flush=True)
        time.sleep(20)
    more = ("problems", "checked") if is_salad(conn["id"]) else ()
    if more:
        print(f"[billing] {BILLS}", file=sys.stderr)
    print(json.dumps({"connected": {k: conn.get(k) for k in ("id", "gpu", "dollars_per_hour", "route", "host", "port",
                                                             *more)},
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
    if is_salad(args.instance):
        raise Unreachable("SaladCloud has no call for this. Save the key in the Portal under SSH Keys, and put it into the "
                          "group's environment variables as RULZ_PUBKEY.")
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


# ---------------------------------------------------------------- paths the instance names (4.14.1 review)
# A copy of rulztrainer/safenames.py (not imported: this file stays standard library only at its top level;
# tests/test_safe_names.py checks that both copies give the same answers). Besides roots, drives, UNC shares and `..`:
# a colon in a part is a Windows alternate data stream (run/status.json:x writes a hidden stream of status.json), a
# device name opens a device (CON, NUL, COM1, ... with any extension, any case), Windows drops a trailing dot or space,
# and control characters are not allowed. The same rule as RulZ Music Trainer 0.9.0's windows_safe_part.

_SUPERSCRIPTS = (chr(0xB9), chr(0xB2), chr(0xB3))  # (built from code points: written as escapes they get mangled)
WINDOWS_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                             *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10)),
                             *(f"COM{s}" for s in _SUPERSCRIPTS), *(f"LPT{s}" for s in _SUPERSCRIPTS)})


def windows_safe_part(part: str) -> bool:
    """A path part Windows treats as a plain file or folder name: no colon, no control character, not a device name
    (with or without an extension, any case), not ending in a dot or a space. "." passes (it names the folder)."""
    if not isinstance(part, str) or not part:
        return False
    if part == ".":
        return True
    if ":" in part or any(ord(c) < 32 or ord(c) == 127 for c in part) or part[-1] in ". ":
        return False
    return part.split(".", 1)[0].strip().upper() not in WINDOWS_DEVICES


def safe_relative(name) -> bool:
    """Whether `name` is a plain relative path that stays inside the folder it is joined to, as text only (no file
    system call: exists() on a UNC path contacts that server): not empty, no root, drive or UNC share, no `..`, and
    every part windows_safe_part. Either slash separates parts."""
    if not isinstance(name, str) or not name or name.startswith(("\\", "/")):
        return False
    pure = PureWindowsPath(name)
    if pure.drive or pure.root or PurePosixPath(name.replace("\\", "/")).is_absolute() or ".." in pure.parts:
        return False
    return bool(pure.parts) and all(windows_safe_part(p) for p in pure.parts)


def listing_problem(files, under: str | None = None) -> str:
    """Why a `files` listing from the instance can't be used ("" when it can), checked before anything here is
    touched: not a list, an entry without a text path and a whole-number size, a path with a line break or that is not
    safe_relative, or with `under`, a path whose first part is not that job folder (a listing naming another run's
    folder would write into that local run)."""
    if not isinstance(files, list):
        return "the instance sent a file list this tool could not read"
    for entry in files:
        name = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(name, str) or "\n" in name or "\r" in name or "\0" in name or not safe_relative(name):
            return f"the instance named an unsafe file path: {str(name)[:120]!r}"
        if under is not None and PureWindowsPath(name).parts[:1] != (under,):
            return f"the instance named a file outside the run folder: {name[:120]!r}"
        size = entry.get("size")
        if not isinstance(size, int) or isinstance(size, bool):
            return f"the instance sent a file list this tool could not read ({name[:120]!r})"
    return ""


class UnsafeMember(tarfile.FilterError):
    """A tar member from the instance whose name (or link target) is not a plain relative path (safe_relative)."""


def safe_member(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo:
    """The tar filter extract uses: a member's name, and a link's target, must be safe_relative (4.14.1 review: the
    data filter alone lets a Windows alternate data stream such as run/status.json:x or a device name such as run/CON
    through), then the data filter (no path outside dest, no device files, sane modes)."""
    names = [member.name.rstrip("/")]
    if member.islnk() or member.issym():
        names.append(member.linkname)
    for name in names:
        if "\n" in name or "\r" in name or not safe_relative(name):
            raise UnsafeMember(f"the instance sent an unsafe file name: {name[:120]!r}")
    return tarfile.data_filter(member, path)


def only_listed(allowed):
    """safe_member, also refusing any member that is not one of the `allowed` files (the checked listing) or a folder
    on the way to one: the tar stream comes from the instance as much as the listing does, so a member the listing
    did not name (another run's folder under the same instance folder, say) is never written. Links: a run holds no
    symlinks, so one is refused; a hard link (GNU tar sends a second name of the same file as one: remote render
    links a picture where copying would double it) only to a listed file this stream already wrote. A name sent twice
    is refused, so nothing is written through a link made earlier in the stream."""
    files = {PureWindowsPath(name).as_posix() for name in allowed}
    folders = {parent.as_posix() for name in files for parent in PurePosixPath(name).parents if parent.parts}
    written: set[str] = set()

    def check(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo:
        member = safe_member(member, path)
        name = PureWindowsPath(member.name.rstrip("/")).as_posix()
        if member.isdir():
            if name not in folders:
                raise UnsafeMember(f"the instance sent a folder it did not list: {name[:120]!r}")
            return member
        if name not in files:
            raise UnsafeMember(f"the instance sent a file it did not list: {name[:120]!r}")
        if name in written:
            raise UnsafeMember(f"the instance sent a file twice: {name[:120]!r}")
        if member.issym() or (member.islnk() and PureWindowsPath(member.linkname).as_posix() not in written):
            raise UnsafeMember(f"the instance sent a link it may not: {name[:120]!r}")
        if not (member.isfile() or member.islnk()):
            raise UnsafeMember(f"the instance sent something that is not a file: {name[:120]!r}")
        written.add(name)
        return member

    return check


PARTIAL_PREFIX = ".rulz_partial-"  # extract's staging folder inside dest: .rulz_partial-<pid>-<random>
PARTIAL_NAME = re.compile(r"\.rulz_partial-(\d+)-[0-9a-f]{8}")  # only folders extract itself names are cleaned up
PARTIAL_STALE = 24 * 3600  # a staging folder of a live pid older than this is a leftover too
PROMOTE_TRIES = 20  # os.replace tries (50 ms apart) while the target file is open (Windows PermissionError)


class PromoteFailed(OSError):
    """A finished download could not be put in place; the staged copy is kept and named."""


def _pid_alive(pid) -> bool:
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    from rulztrainer import storage

    return storage.pid_alive(pid)


def clean_stale_partials(dest: Path) -> None:
    """Remove the staging folders a crashed earlier pull left in dest: those whose pid is not alive, or older than a
    day. A live pull's folder (fresh, live pid) stays, and so does any folder not named exactly as extract names
    its own (.rulz_partial-<pid>-<8 hex>)."""
    try:
        found = [(p, PARTIAL_NAME.fullmatch(p.name)) for p in dest.iterdir()]
        found = [(p, int(m.group(1))) for p, m in found if m and p.is_dir() and not p.is_symlink()]
    except OSError:
        return
    for path, pid in found:
        try:
            old = time.time() - path.stat().st_mtime > PARTIAL_STALE
        except OSError:
            continue
        if old or not _pid_alive(pid):
            shutil.rmtree(path, ignore_errors=True)


def promote(staged: Path, target: Path) -> None:
    """Put a completely written file in its place (os.replace: the old file is never half-written). Retried briefly
    while the target is open; if that (or anything else) fails, the staged file stays where it is and the error
    names it."""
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
        except OSError as e:
            raise PromoteFailed(f"could not put {target} in place ({e}): the downloaded copy is kept at {staged}") from e


def lands_inside(real_dest: str, real_target: str) -> bool:
    """Whether a resolved path is inside the resolved destination; another drive (a junction from C: to D:, where
    commonpath raises ValueError) is outside."""
    try:
        return os.path.commonpath([real_dest, real_target]) == real_dest
    except ValueError:
        return False


def extract(stream, dest: Path, *, progress=None, allowed=None) -> list[str]:
    """Unpack a tar stream from the instance. safe_member refuses names Windows would not treat as plain files and
    paths that would land outside dest; with `allowed` (the listed files), anything else is refused too.
    Each file is written into a dot-named staging folder inside dest and moved over its place (os.replace) once it
    is completely written, so a stream cut in the middle of a file (a dropped ssh) never truncates a good local file,
    and a broken pull keeps what finished. A hard link (to a listed file this stream already wrote) is made as a
    copy of that file. Returns the names written."""
    dest.mkdir(parents=True, exist_ok=True)
    clean_stale_partials(dest)

    class CountingReader:
        def read(self, size):
            data = stream.read(size)
            progress(len(data), 0)
            return data

    check = safe_member if allowed is None else only_listed(allowed)  # once: only_listed remembers what was written
    real_dest = os.path.realpath(dest)
    written: list[str] = []
    stage = dest / f"{PARTIAL_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage.mkdir()
    keep = False
    try:
        with tarfile.open(fileobj=CountingReader() if progress else stream, mode="r|") as tar:
            for member in tar:
                if member.islnk():
                    member = check(member, str(stage))  # raises for anything it may not be
                else:
                    tar.extract(member, stage, filter=check)  # the check (and the data filter) runs first
                raw = member.name.rstrip("/")  # the path as tar wrote it (a backslash is a separator only on Windows)
                name = PureWindowsPath(raw).as_posix()  # as the listing names it
                if os.sep != "\\" and "\\" in raw + (member.linkname if member.islnk() or member.issym() else ""):
                    # elsewhere a backslash is part of a name: the file would not be the listed one
                    raise UnsafeMember(f"the instance sent a name with a backslash: {raw[:120]!r}")
                # the filter checked the path against the staging folder; check the real place too, so a folder link
                # inside dest cannot carry the file outside it
                if not lands_inside(real_dest, os.path.realpath(dest / raw)):
                    raise UnsafeMember(f"{name[:120]!r} would land outside {dest} through a link")
                if member.issym() and not lands_inside(
                        real_dest, os.path.realpath(os.path.join(dest, os.path.dirname(raw), member.linkname))):
                    raise UnsafeMember(f"{name[:120]!r} is a link that would lead outside {dest}")
                if member.isdir():
                    (dest / raw).mkdir(parents=True, exist_ok=True)
                    continue
                if member.islnk():
                    source = dest / member.linkname
                    if not lands_inside(real_dest, os.path.realpath(source)) or not source.is_file():
                        raise UnsafeMember(f"the instance sent a link to a file that is not here: {name[:120]!r}")
                    (stage / raw).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, stage / raw)  # the same file: its time too, so pull_plan sees it as here
                try:
                    promote(stage / raw, dest / raw)
                except PromoteFailed:
                    keep = True  # the staged copy is the only complete one
                    raise
                written.append(name)
                if progress and (member.isfile() or member.islnk()):
                    progress(0, 1)
    finally:
        if not keep:
            shutil.rmtree(stage, ignore_errors=True)
    return written


def fetch(remote: Remote, base: str, files: list[str], dest: Path, *, progress=None) -> list[str]:
    """Copy the files here (extract: only those listed). Returns the asked-for names that did not arrive (a file
    gone on the instance since the listing): the caller does not count them as fetched."""
    proc = subprocess.Popen(remote.command(f"tar -cf - -C {shlex.quote(base)} -T -", in_folder=False),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def feed():  # from a thread: a long list would fill the pipe while tar waits for us to take its output
        proc.stdin.write(("\n".join(files) + "\n").encode("utf-8"))
        proc.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    try:
        written = extract(proc.stdout, dest, progress=progress, allowed=files)  # only what was listed (and checked)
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
    if written is None:  # an extract that does not say what it wrote (a test's fake): nothing known to be missing
        return []
    got = set(written)
    return [f for f in files if PureWindowsPath(f).as_posix() not in got]  # asked for but not in the tar


def fleet_move_in_progress() -> dict | None:
    """The journal of a move of the fleet's downloads folder when a live process is doing it, else None."""
    try:
        move = json.loads((STATE / "fleet" / "state.json").read_text(encoding="utf-8"))["settings"]["move"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(move, dict):
        return None
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    from rulztrainer import storage

    return move if storage.pid_alive(move.get("pid")) else None


def cmd_pull(args) -> int:
    """Copy a job's files here. Files already here at the same size are skipped, so this can repeat during a run."""
    if args.dest:
        dest = Path(args.dest)
    elif is_salad(args.remote.conn["id"]):  # (a folder of its own: the Fleet page's downloads folder is vast.ai's)
        dest = salad().runs_folder(args.remote.conn)
    else:
        if fleet_move_in_progress():
            raise SystemExit("The downloads folder is being moved (from the WebUI's Fleet page). Try again when that is "
                             "done, or pass --dest.")
        root = pulls_root()
        if root != PULLS and not root.is_dir():
            raise SystemExit(f"The downloads folder {root} was not found (is the drive connected?). Change it on the "
                             "WebUI's Fleet page, or pass --dest.")
        dest = root / str(args.remote.conn["id"])
    tests = getattr(args, "tests", None)
    if tests:
        if args.name or args.what or args.step is not None:
            raise SystemExit("--tests cannot be combined with a job, --what or --step")
        if not re.fullmatch(r"[a-z0-9-]+", tests):
            raise SystemExit("Bad test_id")
        download_root = dest.resolve()
        test_root = dest / "_tests"
        dest = test_root / tests
        if test_root.is_symlink() or dest.is_symlink() or not dest.resolve().is_relative_to(download_root):
            raise SystemExit("Test destination is outside the downloads root or is a symlink")
        dest = dest.resolve()
        listing = args.remote.agent_json("files", "--tests", tests)
        if listing_problem(listing.get("files")):  # as text first: no file system call for a UNC path or a device
            raise SystemExit("Unsafe test file path")
        for entry in listing["files"]:
            if not (dest / entry["path"]).resolve().is_relative_to(dest):  # a link inside dest that leads out
                raise SystemExit("Unsafe test file path")
        return pull_and_report(args, listing, dest)
    extra = [a for what in args.what or [] for a in ("--what", what)]
    if args.step is not None:
        extra += ["--step", str(args.step)]
    listing = args.remote.agent_json("files", *([args.name] if args.name else []), *extra)
    problem = listing_problem(listing.get("files"), under=args.name or None)  # before pull_plan looks at any file here
    if problem:
        raise SystemExit(f"Nothing was downloaded: {problem}.")
    return pull_and_report(args, listing, dest)


def pull_and_report(args, listing: dict, dest: Path) -> int:
    """Fetch what is not here yet and print what came; a listed file that never arrived (gone on the instance since
    the listing) is named under not_on_instance, not counted as fetched."""
    todo = pull_plan(listing["files"], dest)
    missing = set(fetch(args.remote, listing["base"], [f["path"] for f in todo], dest) or []) if todo else set()
    got = [f for f in todo if f["path"] not in missing]
    print(json.dumps({"folder": str(dest), "fetched": len(got), "mb": round(sum(f["size"] for f in got) / 1e6, 1),
                      "already_here": len(listing["files"]) - len(todo),
                      "files": [f["path"] for f in got][:args.show],
                      **({"not_on_instance": sorted(missing)[:args.show]} if missing else {})}, indent=1))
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
    .thumbnails. The instance encodes its own cache."""
    if any(part.startswith(".") for part in info.name.split("/")[1:]):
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
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if name.startswith("."):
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
        with tarfile.open(fileobj=counter or proc.stdin, mode="w|") as tar:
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


def cmd_test_start(args) -> int:
    """Start a LoRA test from a local JSON spec."""
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if spec.get("companions"):  # as the tab refuses it: the files are here, and an older Trainer there renders without
        print("Also load (the spec's companions) works on this PC only for now: remove them from the spec.",
              file=sys.stderr)
        return 1
    if not spec.get("test_id"):
        spec["test_id"] = "t" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    print(f"Test ID: {spec['test_id']}", flush=True)
    keep = ["--keep-done"] if getattr(args, "keep_done", False) else []
    return forward(args.remote.agent("test-start", *keep, config=json.dumps(spec).encode("utf-8"), retry=False))


def cmd_push(args) -> int:
    """Copy a local file or folder to a folder on the instance, relative to the install: a dataset, say. Hidden files
    and folders inside it (its .rulz_cache) stay here unless --with-cache."""
    source = Path(args.source)
    if not source.exists():
        print(f"{source} does not exist", file=sys.stderr)
        return 1
    send(args.remote, [(source, source.resolve().name)], args.target, hidden=args.with_cache)
    print(f"{source} -> {args.target}/{source.resolve().name}")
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
        return forward(args.remote.run("supervisorctl restart rulztrainer", in_folder=False))
    print("The next run uses this code. The WebUI itself keeps its old code until --restart-webui.")
    return 0


def cmd_wait(args) -> int:
    """Block until a job ends, printing its progress. Exit 0 when it finished, 1 when it failed, 2 at --timeout, 3 when
    the instance stays out of reach for --max-down seconds. Survives dropped connections."""
    try:
        return wait_for_job(args)
    finally:
        if is_salad(getattr(args, "instance", None)):  # (nobody else stops it: no boot timer, no Fleet)
            print(f"[billing] {BILLS}", file=sys.stderr)


def wait_for_job(args) -> int:
    deadline = time.time() + args.timeout if args.timeout else None
    down_since, last = None, None
    while True:
        try:
            done = args.remote.agent("poll", *([args.name] if args.name else []))
        except Moved:  # (the run is gone: waiting on would end in "no such job", which reads as a failed run)
            raise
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
            config = Path(next(items)).read_bytes()
        else:
            out.append(item)
    return out, config


def instance_id(text: str) -> int | str:
    """--instance: vast.ai's whole number, or salad:<container group>."""
    return salad().SALAD.parse(text) if is_salad(text) else int(text)


def global_options() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--instance", type=instance_id, default=int(os.environ.get("RULZ_VAST_INSTANCE") or 0) or None,
                    help="instance id; default: the running RulZ AI Trainer instance. salad:GROUP for a SaladCloud "
                         "container group")
    ap.add_argument("--key", help="ssh private key; default: ssh's own choice, or RULZ_VAST_KEY (RULZ_SALAD_KEY)")
    ap.add_argument("--dir", default=os.environ.get("RULZ_VAST_DIR") or REMOTE_DIR, help="the install on the instance")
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
    p.add_argument("--tests", metavar="TEST_ID", help="fetch all files for this test")
    p.add_argument("--what", action="append", choices=("logs", "probes", "samples", "maps", "loras", "best", "all"),
                   help="repeatable; default logs; maps: the training_maps folder")
    p.add_argument("--step", type=int, help="only this step's images and LoRA")
    p.add_argument("--dest", help="default: ~/.rulz_vast/runs/<instance>")
    p.add_argument("--show", type=int, default=20, help="how many fetched file names to list")
    p = command("test-start", cmd_test_start)
    p.add_argument("--spec", required=True, help="local JSON spec")
    p.add_argument("--keep-done", action="store_true", help="start a test of this id again and keep what it finished")
    p = command("push", cmd_push)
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
            # answer was lost would otherwise hit the next job of the queue; a Kill that worked would be refused; an
            # ask that came through would save or render twice)
            once = (words[0] in ("start", "stop", "ask", "test-stop")
                    or (words[0] == "update" and "--check" not in words))
            done = Remote(opts.instance, opts.key, opts.dir).agent(*words, config=config, retry=not once)
            code = forward(done)
            if words[0] == "ask" and code in (SSH_FAILED, TIMED_OUT):
                print(NO_ANSWER, file=sys.stderr)
            return code
        args = parser().parse_args(argv)
        if args.func is not cmd_connect:
            args.remote = Remote(args.instance, args.key, args.dir)
        return args.func(args)
    except Unreachable as e:
        print(f"[unreachable] {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
