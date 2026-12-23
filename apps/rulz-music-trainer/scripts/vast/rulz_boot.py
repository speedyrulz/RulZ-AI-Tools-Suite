# Copied from rulztrainer 4.153.0 apps/RulzTrainer/scripts/vast/rulz_boot.py
# Adapted for RulZ Music Trainer: names from music_identity, a race's runs, RulZ AI Trainer's `contact`
"""The boot timer of a rented vast.ai instance (RulZ AI Trainer's docs/vast-send-contract.md, section 14): a small
program in the instance's own start command that stops the instance when this PC does not connect in time. Standard
library only.

MT: only instances this app rented have it. Folder and mark are this app's own (music_identity), so that the two
trainers' timers never take each other's files, process or start command for their own. A race's runs count as in use
also when the race's runner is dead, as the agent's busy() has it. On an instance RulZ AI Trainer rented, every look of
this app touches the `contact` file of that app's timer (RT_CONTACT), and nothing else of it.

This PC's side: what the dialogs say (the texts below are the only copies), and the pieces rulz_market.py (the start
command) and rulz_send.py (contact, off, state) use."""
from __future__ import annotations

import base64
import functools
import gzip
import json
import re

import music_identity  # MT: folder, mark and install folder

WAIT_FLOOR = 30  # minutes: a slow start must not stop a good machine, whatever idle minutes are set


def wait_minutes(idle_minutes) -> int:
    """How long a machine waits for this PC from its start-up: the send's idle minutes, never less than WAIT_FLOOR."""
    return max(WAIT_FLOOR, int(idle_minutes))


# ---------------------------------------------------------------- what the dialogs say


def covered_text(minutes) -> str:
    """A rent or start whose machine has the timer."""
    return (f"The machine also has its own timer from its start-up: if this PC does not connect within {int(minutes)} "
            "minutes, it stops itself.")


LEAVE_TEXT = "Nothing stops this machine by itself, also when this PC is off: it bills until you stop it."
NO_TIMER_TEXT = ("This machine has no timer of its own at start-up: if this PC goes off before it connects, nothing stops "
                 "it. Keep this PC on until the run has started.")


def uncovered_text(problem: str) -> str:
    """A rent from a template the timer cannot be added to (`problem`: Market.boot_timer_problem's sentence)."""
    return f"{problem} {NO_TIMER_TEXT}"


# what a send says


def record_text(timer: dict) -> str:
    """The warning on a send whose rental record does not say `set` ("" when it does), until the machine answers."""
    state = timer.get("state")
    if state == "uncovered":
        return uncovered_text(timer.get("why") or "The start-up timer could not be added.")
    if state == "missing":
        return f"vast.ai shows another start command on this machine than the one this app sent. {NO_TIMER_TEXT}"
    if state == "unknown":
        return ("vast.ai does not show this machine's start command, so it is not certain that it has its own timer. "
                "Keep this PC on until it has connected.")
    return ""


def stopped_itself_text(minutes, contacted: bool) -> str:
    """Why a send failed whose machine stopped itself before the watchdog guarded it."""
    why = (f"this PC had not been in contact with it for {int(minutes)} minutes" if contacted else
           f"this PC had not connected within {int(minutes)} minutes of its start")
    return (f"The machine stopped itself: {why}. Nothing ran on it; only its disk still bills. Start it on the Rent GPUs "
            "tab and press Retry here, or destroy it.")


# ---------------------------------------------------------------- the program on the machine

FOLDER = music_identity.BOOT_FOLDER  # on the container's disk: it survives a stop and start (rulz_agent.py repeats it)
MARK = music_identity.BOOT_MARK  # in every start command of ours, and in the command line of the running program
RT_FOLDER = music_identity.RT_BOOT_FOLDER  # MT: RulZ AI Trainer's timer, on an instance that app rented
ONSTART_LIMIT = 4048  # what vast.ai takes as a start command, the template's own included
STOP_FAILED = "Stop failed"  # how the program's `last` begins when a stop it asked for was not accepted
_STOP_NEVER = re.compile(STOP_FAILED + r": (?:no |refused|4(?!08|29)\d\d)")  # no key, or one that is not accepted
PHASES = ("off", "standby", "waiting", "stopping")

# Packed into the start command (packed_source below), so every byte counts. Comments on lines of their own, no
# docstrings inside functions and no strings over several lines: small_source() drops whole lines only.
BOOT_PROGRAM = r'''"""RulZ Music Trainer's boot timer for a rented vast.ai instance: stops this instance when nobody connects in time."""
import glob
import json
import os
import sys
import time
from urllib.request import Request, urlopen


def text(path):
    # ("" when it cannot be read)
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except Exception:
        return ""


def load(path):
    try:
        data = json.loads(text(path))
    except Exception:
        data = None
    return data if isinstance(data, dict) else {}


def write(path, data):
    # only a change, whole or not at all; a full disk leaves the old file (the process has its own copy)
    if load(path) == data:
        return
    try:
        with open(path + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def mtime(path):
    # only a missing file is "not there": any other error fails the look, which then stops nothing
    try:
        return os.stat(path).st_mtime
    except FileNotFoundError:
        return 0


class Timer:
    def __init__(self, folder, minutes, root="INSTALL_FOLDER", proc="/proc", env="/etc/environment"):
        self.folder = folder + "/"
        self.minutes = int(minutes)
        self.root = root + "/"
        # the jobs and the LoRA tests of every RulZ trainer on this machine (the AI Trainer may be beside this one)
        self.jobs = os.path.dirname(root) + "/*/"
        self.proc = proc
        self.env = env
        # copies of what the files say, for a disk that takes no writes
        self.at = self.used = self.tried = 0
        self.drift = 0
        self.state = {}
        # this start of the container: a process never outlives it, so it is read once
        stat = text(proc + "/1/stat").rpartition(")")[2].split()
        self.key = time.time()
        if len(stat) > 19:
            self.key = stat[19] + text(proc + "/sys/kernel/random/boot_id")

    def runs(self, pid, word):
        return word in text("%s/%s/cmdline" % (self.proc, pid))

    def busy(self):
        for path in glob.glob(self.jobs + ".webui_*job.json") + glob.glob(self.jobs + "output/_tests/*/status.json"):
            data = load(path)
            # a race: its runner, and the run it started, which goes on when the runner is dead
            race = os.path.join(os.path.dirname(path), str(data.get("job_dir")), "race.json")
            runs = load(race).get("runs")
            for file, job in [(path, data)] + [(race, run) for run in (runs if isinstance(runs, list) else [])]:
                if isinstance(job, dict) and job.get("state") not in ("refused", "done", "stopped", "failed"):
                    if self.runs(job.get("pid"), "python") and mtime(file) >= self.at:
                        return True

    def save(self, phase, **more):
        old = self.state
        new = {"v": 1, "pid": os.getpid(), "minutes": self.minutes, "phase": phase, "since": time.time(), "asked": 0}
        if old.get("phase") == phase:
            new.update(since=old.get("since"), asked=old.get("asked"))
        new["last"] = old.get("last", "")
        new.update(more)
        self.state = new
        write(self.folder + "state.json", new)

    def look(self):
        now = time.time()
        boot = load(self.folder + "boot")
        if not self.at and boot.get("key") == self.key:
            self.at = boot["at"]
            self.state = load(self.folder + "state.json")
        if not 0 < self.at <= now + 60:
            self.at = now
        write(self.folder + "boot", {"key": self.key, "at": self.at})
        # a clock that was set forward or back makes every age wrong: a full new wait
        was = self.drift
        self.drift = now - time.monotonic()
        jump = was and abs(self.drift - was) > 60
        contact = mtime(self.folder + "contact")
        off = mtime(self.folder + "off")
        used = self.folder + "used"
        dog = load(self.root + "output/_watchdog/state.json")
        guarded = dog.get("armed") and not dog.get("fired") and self.runs(dog.get("pid"), "watch.py")
        if off or guarded or jump or self.busy():
            self.used = now
            try:
                open(used, "a").close()
                os.utime(used, (now, now))
            except OSError:
                pass
        if off or guarded:
            return self.save("off" if off else "standby")
        seen = [t for t in (self.at, self.used, contact, mtime(used)) if t <= now + 60]
        if now - max(seen) < self.minutes * 60:
            return self.save("waiting")
        # written before the last look at contact and off: the PC writes those first and reads this after
        self.save("stopping")
        if 0 <= now - self.state["asked"] < 600 or 0 <= now - self.tried < 60:
            return
        if mtime(self.folder + "off") or mtime(self.folder + "contact") != contact:
            return self.save("waiting")
        self.tried = now
        why = self.stop()
        self.save("stopping", last=why, asked=0 if why else now)

    def stop(self):
        env = dict(os.environ)
        for line in (text(self.env) + "\n" + text(self.proc + "/1/environ").replace("\0", "\n")).split("\n"):
            name, _, value = line.replace("export ", "").partition("=")
            env[name] = value.strip("'\" \r") or env.get(name)
        ident = (env.get("CONTAINER_ID") or env.get("VAST_CONTAINERLABEL") or "").replace("C.", "")
        key = env.get("CONTAINER_API_KEY")
        if not ident.isdigit() or not key:
            return "Stop failed: no CONTAINER_ID or CONTAINER_API_KEY"
        url = "https://console.vast.ai/api/v0/instances/%s/" % ident
        head = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        try:
            with urlopen(Request(url, b'{"state":"stopped"}', head, method="PUT"), timeout=30) as reply:
                done = json.loads(reply.read().decode())["success"] is True
            return "" if done else "Stop failed: refused"
        except Exception as e:
            return "Stop failed: %s" % getattr(e, "code", type(e).__name__)

    def tick(self):
        try:
            self.look()
        except Exception as e:
            self.save(self.state.get("phase", "waiting"), last="Look failed: " + type(e).__name__, asked=0)


def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    try:
        import fcntl
        lock = open(folder + "/lock", "a")
        # LOCK_EX | LOCK_NB
        fcntl.flock(lock, 6)
    except BlockingIOError:
        return 0
    except (ImportError, OSError):
        pass
    timer = Timer(folder, *sys.argv[1:])
    while True:
        timer.tick()
        time.sleep(15)


if __name__ == "__main__":
    sys.exit(main())
'''.replace("INSTALL_FOLDER", music_identity.REMOTE_DIR)  # MT: this app's install folder


def small_source() -> str:
    """BOOT_PROGRAM as it lies on the machine: no docstring, comment or blank lines, one space per indent level, none
    around operators and after commas and keys (no string in it may hold such a space: a test compares the programs)."""
    out = []
    for line in BOOT_PROGRAM.replace("\r\n", "\n").split("\n"):
        body = line.lstrip(" ")
        if body and not body.startswith(("#", '"""')):
            indent = " " * ((len(line) - len(body)) // 4)
            body = re.sub(r" ([-+*<>=!]=?|[%|]) ", r"\1", body)
            out.append(indent + body.replace(", ", ",").replace('": ', '":'))
    return "\n".join(out) + "\n"


@functools.lru_cache(maxsize=1)
def packed_source() -> str:
    """small_source() gzipped (no time in it, so the same program always packs the same) and in base64."""
    return base64.b64encode(gzip.compress(small_source().encode("utf-8"), 9, mtime=0)).decode("ascii")


def timer_command(minutes) -> str:
    """Our part of the start command, one line of POSIX sh. It is a subshell that starts the program detached, so the
    template's own `wait`, `set -e`, `exec` and variables never meet it; `|| :` keeps a shebang's -e from ending the
    script here. The program is unpacked beside the old one and moved over it: on a full disk the old one stays. The
    loop starts it again after a crash; a second copy exits with 0 and ends its loop."""
    loop = (f"while ! $(command -v python3||echo /venv/main/bin/python) {FOLDER}/boot.py {int(minutes)};"
            "do sleep 15;done")
    return (f"(D={FOLDER};mkdir -p $D;echo {packed_source()}|base64 -d|gunzip>$D/new&&mv -f $D/new $D/boot.py;"
            f"$(command -v setsid) nohup sh -c '{loop}' &) >/dev/null 2>&1 </dev/null||:")


_SHELL_SHEBANG = re.compile(r"#!\s*(?:\S*/)?(?:env\s+(?:-S\s+)?(?:\S*/)?)?(?:ba)?sh(?:\s.*)?")


def start_command(minutes, own: str = "") -> str:
    """The whole start command: the template's shebang line when it has one, our part, the template's own text as it
    is. Raises ValueError when own_problem() has something to say."""
    problem = own_problem(own)
    if problem:
        raise ValueError(problem)
    first, rest = "", own or ""
    if rest.startswith("#!"):
        first, _, rest = rest.partition("\n")
        first += "\n"
    return first + timer_command(minutes) + ("\n" + rest if rest else "")


def own_problem(own, runtype="") -> str:
    """Why the timer cannot be added to a template with this start command and launch mode ("" when it can). Nothing
    of the start command is in the sentence: it may hold secrets."""
    own = own if isinstance(own, str) else ""
    if "args" in str(runtype or "").lower().split():
        return "This template does not use a start command, so the start-up timer cannot be added."
    if own.startswith("#!") and not _SHELL_SHEBANG.fullmatch(own.partition("\n")[0].rstrip()):
        return "This template's start command is not a shell script, so the start-up timer cannot be added."
    if len(timer_command(1440).encode("utf-8")) + len(own.encode("utf-8", "replace")) + 1 > ONSTART_LIMIT:
        return "This template's start command is too long for the start-up timer to be added."
    return ""


# ---------------------------------------------------------------- what this PC sends over ssh

# Plain sh, without anything of the trainer's: it works before any install. The file is written first and the state read
# after, so either the program sees the PC or the PC reads "stopping". Prints "RULZ_BOOT <program lives> <done> <state>"
# (nothing on a machine without the timer) and always ends with 0: ssh's own failure is the only other exit code.
_ANSWER = ("S=$(cat $D/state.json 2>/dev/null);P=$(echo \"$S\"|sed -n 's/.*\"pid\": *\\([0-9][0-9]*\\).*/\\1/p');A=0;"
           f"grep -q '{MARK}' /proc/${{P:-0}}/cmdline 2>/dev/null&&A=1;echo \"RULZ_BOOT $A $O $S\"")
# MT: the same for RulZ AI Trainer's timer where there is one: without it, hours of this app's work on that app's
# instance (an install, an upload) would look like nobody being there. Only `contact`: its `off` and its state are that
# app's. It prints nothing and its failure does not matter.
RT_CONTACT = f"[ ! -d {RT_FOLDER} ]||touch {RT_FOLDER}/contact 2>/dev/null"
RT_CONTACT_LINE = f"{RT_CONTACT};true"
CONTACT_LINE = (f"{RT_CONTACT};D={FOLDER};O=0;if [ -d $D ];then touch $D/contact&&rm -f $D/off&&O=1;{_ANSWER};fi;true")
# the folder is made here: ssh can answer before the start command ran, and the program must then find the file
OFF_LINE = f"D={FOLDER};O=0;mkdir -p $D;touch $D/off&&O=1;{_ANSWER};true"


def parse_answer(stdout) -> dict | None:
    """What CONTACT_LINE or OFF_LINE printed, as timer_state() gives it plus `done` (the file was written); None when the
    line is not there (no timer on that machine). Other lines around it (a login message) do not matter."""
    text = stdout.decode("utf-8", "replace") if isinstance(stdout, (bytes, bytearray)) else str(stdout or "")
    for line in text.splitlines():
        words = line[line.find("RULZ_BOOT "):].split(" ", 3) if "RULZ_BOOT " in line else []
        if len(words) >= 3 and words[1] in ("0", "1") and words[2] in ("0", "1"):
            try:
                state = json.loads(words[3]) if len(words) > 3 else {}
            except ValueError:
                state = {}
            return dict(timer_state(dict(state if isinstance(state, dict) else {}, alive=words[1] == "1")),
                        done=words[2] == "1")
    return None


def timer_state(raw) -> dict | None:
    """A machine's state.json (with `alive` and, from the agent, `off`) as the manager uses it: {"alive", "phase", "off",
    "minutes", "stop_failed"}. The phase is "" unless the program lives: what a dead one wrote says nothing about now.
    stop_failed: this machine cannot stop itself. The program keeps the reason of its last try, so one that passes (the
    network, a busy vast.ai) only counts while it is still trying."""
    if not isinstance(raw, dict):
        return None
    alive = bool(raw.get("alive"))
    phase = raw.get("phase") if alive and raw.get("phase") in PHASES else ""
    minutes, last = raw.get("minutes"), str(raw.get("last") or "")
    failed = bool(_STOP_NEVER.match(last)) or (phase == "stopping" and last.startswith(STOP_FAILED))
    return {"alive": alive, "phase": phase, "off": bool(raw.get("off")),
            "minutes": minutes if isinstance(minutes, int) and minutes > 0 else None,
            "stop_failed": alive and failed}
