"""The boot timer of a rented vast.ai instance (docs/vast-send-contract.md, section 14): a small program in the instance's
own start command that stops the instance when this PC does not connect in time. Standard library only.

This PC's side: what the dialogs say (the texts below are the only copies), and the pieces rulz_market.py (the start
command) and rulz_send.py (contact, off, state) use."""
from __future__ import annotations

import base64
import functools
import gzip
import json
import math
import re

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

FOLDER = "/root/.rulz-boot"  # on the container's disk: it survives a stop and start (rulz_agent.py has the same one)
MARK = ".rulz-boot"  # in every start command of ours, and in the command line of the running program
ONSTART_LIMIT = 4048  # what vast.ai takes as a start command, the template's own included
STOP_FAILED = "Stop failed"  # how the program's `last` begins when a stop it asked for was not accepted
_STOP_NEVER = re.compile(STOP_FAILED + r": (?:no |refused|4(?!08|29)\d\d)")  # no key, or one that is not accepted
PHASES = ("off", "standby", "waiting", "stopping")

# Packed into the start command (packed_source below), so every byte counts. Comments on lines of their own, no
# docstrings inside functions and no strings over several lines: small_source() drops whole lines only.
BOOT_PROGRAM = r'''"""RulZ AI Trainer's boot timer for a rented vast.ai instance: stops this instance when nobody connects in time."""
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
    def __init__(self, folder, minutes, root="/workspace/RulzTrainer", proc="/proc", env="/etc/environment"):
        self.folder = folder + "/"
        self.minutes = int(minutes)
        self.root = root + "/"
        # the jobs of every RulZ trainer on this machine (the Music Trainer may be installed beside this one)
        self.jobs = os.path.dirname(root) + "/*/.webui_*job.json"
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
        for path in glob.glob(self.jobs) + glob.glob(self.root + "output/_tests/*/status.json"):
            data = load(path)
            if data.get("state") not in ("refused", "done", "stopped", "failed"):
                if self.runs(data.get("pid"), "python") and mtime(path) >= self.at:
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
'''


# ---------------------------------------------------------------- the same program with an hour limit

CAP_RESERVE = 30  # minutes the machine's own limit is later than the approved hours: time to fetch the files
CAP_WINDOW = 30  # minutes a machine whose limit was reached before runs after each new start: time to fetch the files
PROOF_OK = "ok"  # what `proof` says once the machine read its own instance with its own key
PROOF_NEVER = "no CONTAINER_ID or CONTAINER_API_KEY"  # and the one reason that no later try can change

# Only a workflow's rent carries this (contract section 15). It is BOOT_PROGRAM with the class below on top: a machine
# without a limit gets exactly the program it always got. The seconds the machine ran are added up from the monotonic
# clock and kept in two files. The limit is looked at first at every look, by code that cannot raise, and nothing that
# keeps a machine up (off, standby, contact, a run, a clock that was set) is asked before it. `end` is the count at which
# this start of the container stops: the limit, or CAP_WINDOW later than the count at a start that found it reached. It is
# set once per start and kept with the count, so nothing but a new start of the container gives a new one.
_CAP_CLASS = r'''def number(data, name):
    # (-1 when it is not one; NaN is not one either)
    value = data.get(name)
    return value if isinstance(value, (int, float)) and value >= 0 else -1


class Cap(Timer):
    def __init__(self, folder, minutes, cap, *more):
        Timer.__init__(self, folder, minutes, *more)
        self.cap = int(cap)
        self.proof = ""
        self.mono = time.monotonic()
        self.next = self.mono
        self.end = 60 * self.cap
        self.lost = 1e9
        # (no line break in state.json's text: a shell's echo, on the way to the PC, may write it out)
        if isinstance(self.key, str):
            self.key = self.key.strip()
        # the higher count of the two files; a file that is there but cannot be read, and no other: the limit is reached
        kept = load(self.folder + "ran")
        copy = load(self.folder + "state.json")
        self.ran = max(number(kept, "ran"), number(copy, "ran"))
        add = 120
        if self.ran < 0:
            self.ran = self.end
            if not os.path.exists(self.folder + "ran"):
                self.ran = add = 0
        # the same start of the container: the time without this program counts too. A new start (or the second copy):
        # nobody knows how long it went on after the last count, so more than the longest time between two counts is
        # added (15 s of sleep and two requests of 30 s). It can only end the machine earlier
        whole = number(kept, "ran") >= 0
        if not whole:
            kept = copy
        same = kept.get("key") == self.key
        if same and number(kept, "mono") >= 0:
            self.ran += max(0, self.mono - kept["mono"])
            if whole:
                add = 0
        self.ran += add
        # (only a key with the host's boot id in it can tell a new start from a new program: no more time without one,
        # and none for the first good key after it)
        if same or "-" not in str(self.key) or "-" not in str(kept.get("key", "-")):
            self.end = max(self.end, number(kept, "end"))
        elif self.ran >= self.end:
            self.end = self.ran + 1800

    def save(self, phase, **more):
        more.update(cap=self.cap, ran=int(self.ran), end=int(min(self.end, self.lost)), key=self.key, mono=self.mono)
        Timer.save(self, phase, proof=self.proof, **more)
        if load(self.folder + "state.json") != self.state:
            self.over("state.json", json.dumps(self.state))

    def over(self, name, data):
        # a full disk still takes the bytes in the place of the old ones
        try:
            with open(self.folder + name, "r+") as f:
                f.write(data)
                f.truncate()
            return True
        except Exception:
            pass

    def count(self):
        now = time.monotonic()
        self.ran += max(0, now - self.mono)
        self.mono = now
        data = json.dumps({"ran": self.ran, "end": self.end, "mono": now, "key": self.key}).ljust(200)
        path = self.folder + "ran"
        try:
            with open(path + ".tmp", "w") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(path + ".tmp", path)
        except Exception:
            if not self.over("ran", data):
                # a new start would not know of this time: half an hour of it at most, unless it can be saved again
                self.lost = min(self.lost, self.ran + 1800)
                return
        self.lost = 1e9

    def tick(self):
        self.count()
        if self.ran < min(self.end, self.lost):
            if self.proof != "ok":
                self.proof = self.stop(None, "GET")[13:] or "ok"
            return Timer.tick(self)
        self.save("stopping")
        if self.mono >= self.next:
            why = self.stop()
            self.next = self.mono + (60 if why else 600)
            self.save("stopping", last=why, asked=0 if why else time.time())


'''


def _swapped(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"The start-up program has changed: {old!r} is in it {text.count(old)} times.")
    return text.replace(old, new)


def cap_program() -> str:
    """BOOT_PROGRAM with the hour limit: Cap(folder, minutes, cap minutes) in place of Timer, and a stop() that can also
    read the instance it would stop (the proof that this machine can reach vast.ai with its own key)."""
    text = _swapped(BOOT_PROGRAM.replace("\r\n", "\n"), "def main():\n",
                    _CAP_CLASS.replace("\r\n", "\n") + "def main():\n")
    text = _swapped(text, "timer = Timer(folder", "timer = Cap(folder")
    text = _swapped(text, "def stop(self):", "def stop(self, data=b'{\"state\":\"stopped\"}', method=\"PUT\"):")
    text = _swapped(text, "Request(url, b'{\"state\":\"stopped\"}', head, method=\"PUT\")",
                    "Request(url, data, head, method=method)")
    return _swapped(text, "done = json.loads(reply.read().decode())[\"success\"] is True",
                    "done = json.loads(reply.read().decode())\n"
                    "                row = done.get(\"instances\")\n"
                    "                row = row[0] if isinstance(row, list) else row\n"
                    "                done = done[\"success\"] is True if data else str(row[\"id\"]) == ident")


def small_source(program: str | None = None) -> str:
    """BOOT_PROGRAM (or `program`) as it lies on the machine: no docstring, comment or blank lines, one space per indent
    level, none around operators and after commas and keys (no string in it may hold such a space: a test
    compares the programs)."""
    out = []
    for line in (program or BOOT_PROGRAM).replace("\r\n", "\n").split("\n"):
        body = line.lstrip(" ")
        if body and not body.startswith(("#", '"""')):
            indent = " " * ((len(line) - len(body)) // 4)
            body = re.sub(r" ([-+*<>=!]=?|[%|]) ", r"\1", body)
            out.append(indent + body.replace(", ", ",").replace('": ', '":'))
    return "\n".join(out) + "\n"


@functools.lru_cache(maxsize=2)
def packed_source(capped: bool = False) -> str:
    """small_source() gzipped (no time in it, so the same program always packs the same) and in base64."""
    text = small_source(cap_program() if capped else None)
    return base64.b64encode(gzip.compress(text.encode("utf-8"), 9, mtime=0)).decode("ascii")


def timer_command(minutes, cap=None) -> str:
    """Our part of the start command, one line of POSIX sh. It is a subshell that starts the program detached, so the
    template's own `wait`, `set -e`, `exec` and variables never meet it; `|| :` keeps a shebang's -e from ending the
    script here. The program is unpacked beside the old one and moved over it: on a full disk the old one stays. The
    loop starts it again after a crash; a second copy exits with 0 and ends its loop. `cap`: the minutes the machine may
    run in all (a workflow's rent); without it the command is what it was before there was one."""
    args = f"{int(minutes)}" if cap is None else f"{int(minutes)} {int(cap)}"
    loop = (f"while ! $(command -v python3||echo /venv/main/bin/python) {FOLDER}/boot.py {args};"
            "do sleep 15;done")
    packed = packed_source(cap is not None)
    return (f"(D={FOLDER};mkdir -p $D;echo {packed}|base64 -d|gunzip>$D/new&&mv -f $D/new $D/boot.py;"
            f"$(command -v setsid) nohup sh -c '{loop}' &) >/dev/null 2>&1 </dev/null||:")


_SHELL_SHEBANG = re.compile(r"#!\s*(?:\S*/)?(?:env\s+(?:-S\s+)?(?:\S*/)?)?(?:ba)?sh(?:\s.*)?")


def cap_minutes(hours) -> int:
    """The machine's own limit for an approval of so many hours: a started minute counts, plus the time to fetch."""
    return math.ceil(float(hours) * 60 - 1e-6) + CAP_RESERVE


def start_command(minutes, own: str = "", cap=None) -> str:
    """The whole start command: the template's shebang line when it has one, our part, the template's own text as it
    is. Raises ValueError when own_problem() has something to say."""
    problem = own_problem(own, cap=cap)
    if problem:
        raise ValueError(problem)
    first, rest = "", own or ""
    if rest.startswith("#!"):
        first, _, rest = rest.partition("\n")
        first += "\n"
    return first + timer_command(minutes, cap) + ("\n" + rest if rest else "")


def own_problem(own, runtype="", cap=None) -> str:
    """Why the timer cannot be added to a template with this start command and launch mode ("" when it can). Nothing
    of the start command is in the sentence: it may hold secrets."""
    own = own if isinstance(own, str) else ""
    if "args" in str(runtype or "").lower().split():
        return "This template does not use a start command, so the start-up timer cannot be added."
    if own.startswith("#!") and not _SHELL_SHEBANG.fullmatch(own.partition("\n")[0].rstrip()):
        return "This template's start command is not a shell script, so the start-up timer cannot be added."
    if len(timer_command(1440, cap).encode("utf-8")) + len(own.encode("utf-8", "replace")) + 1 > ONSTART_LIMIT:
        return "This template's start command is too long for the start-up timer to be added."
    return ""


# ---------------------------------------------------------------- what this PC sends over ssh

# Plain sh, without anything of the trainer's: it works before any install. The file is written first and the state read
# after, so either the program sees the PC or the PC reads "stopping". Prints "RULZ_BOOT <program lives> <done> <state>"
# (nothing on a machine without the timer) and always ends with 0: ssh's own failure is the only other exit code.
_ANSWER = ("S=$(cat $D/state.json 2>/dev/null);P=$(echo \"$S\"|sed -n 's/.*\"pid\": *\\([0-9][0-9]*\\).*/\\1/p');A=0;"
           f"grep -q '{MARK}' /proc/${{P:-0}}/cmdline 2>/dev/null&&A=1;echo \"RULZ_BOOT $A $O $S\"")
CONTACT_LINE = (f"D={FOLDER};O=0;if [ -d $D ];then touch $D/contact&&rm -f $D/off&&O=1;{_ANSWER};fi;true")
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
    out = {"alive": alive, "phase": phase, "off": bool(raw.get("off")),
           "minutes": minutes if isinstance(minutes, int) and minutes > 0 else None,
           "stop_failed": alive and failed}
    if "cap" in raw:  # a machine with an hour limit: its minutes, the seconds it ran, the count at which this start of
        # it ends, whether it could read itself
        for name in ("cap", "ran", "end"):
            value = raw.get(name)
            out[name] = value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
        out["proof"] = str(raw.get("proof") or "")[:80]
    return out


def cap_check(state: dict | None, minutes) -> tuple[str, str]:
    """The first contact with a machine that must end itself after `minutes` of running: ("ok", ""), ("wait", why) or
    ("bad", why). `state` is timer_state()'s or parse_answer()'s (None: nothing of ours answered). "wait" can still
    become "ok" (ssh answers before the start command ran; vast.ai refuses a good key now and then), so the caller
    looks again until its deadline and then treats it as "bad". "bad" does not pass."""
    if state is None or not state.get("alive"):
        return "wait", "The machine's own hour limit is not running."
    if "cap" not in state:
        return "bad", "The machine runs a start-up timer without an hour limit."
    if state["cap"] != int(minutes):
        return "bad", f"The machine's own limit is {state['cap']} minutes, not the {int(minutes)} it was rented with."
    if state["ran"] is None:
        return "wait", "The machine does not say how long it has run."
    if state["ran"] >= 60 * state["cap"]:
        return "bad", "The machine has reached its hour limit and stops itself."
    if state["proof"] == PROOF_NEVER:
        return "bad", "The machine has no vast.ai key of its own, so it could not stop itself."
    if state["proof"] != PROOF_OK:
        return "wait", ("The machine could not reach vast.ai with its own key, so it could not stop itself"
                        + (f" ({state['proof']})." if state["proof"] else " yet."))
    return "ok", ""


def cap_ends_at(state: dict, now: float) -> float | None:
    """When (epoch seconds) a machine with an hour limit stops itself if it keeps running from now on: at its limit, or at
    the end of the CAP_WINDOW it has after a start that found the limit reached."""
    if state.get("cap") is None or state.get("ran") is None:
        return None
    return now + max(0, max(60 * state["cap"], state.get("end") or 0) - state["ran"])


def cap_reached(state: dict | None) -> bool:
    """Whether a machine (timer_state()'s answer) has used up its hour limit. It never gets hours again, so nothing is
    started on it: when it runs, then for CAP_WINDOW minutes after a start, to fetch files."""
    return bool(state) and None not in (state.get("cap"), state.get("ran")) and state["ran"] >= 60 * state["cap"]


def cap_window(state: dict | None) -> bool:
    """Whether a machine is in that time now: started again after its limit was reached."""
    return cap_reached(state) and state["alive"] and state["ran"] < (state.get("end") or 0)
