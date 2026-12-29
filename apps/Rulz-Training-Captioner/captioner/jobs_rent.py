"""The rented machine of a workflow's `caption` step, as the job commands see it (docs/workflow-steps.md in the suite
repository, "On a rented machine"; the rules are docs/job-contract.md's "Rentals"). `caption` (jobs_vast.py) and
`rental-end` (jobs_end.py) share it: vast.ai's account, the folder of a rental on this PC, the way to the machine, the
proof before a delete, and the end of a machine.

It uses the scripts of vast.py, and never VastEngine or vast_runs.json: the window neither offers nor ends these machines.
VastApi.create is never used either, because it deletes what it finds after an unclear answer.

The folder of a rental lies in the Captioner's own data folder (workflow_rentals/<start key>), so that both commands reach
it, one at a time (a lock file):

| File | What |
| --- | --- |
| lock | Held by the command that works on the machine |
| rental.json | {"rental", "out", "account", "user", "machine", "host", "hours", "most"}: a copy of the rental, whose step it is, a
mark of the vast.ai key and the number of its account, the machine and its host, the hours and what it could cost at most when it
was rented |
| known_hosts, setup.sh, upload.tar | For ssh, and what is sent (the tar is removed once it is there) |
| round-<n>.json | {"phase", "ids": {name on the machine: id of the picture}}, written before the round is sent |
| results-<n>.jsonl | The captions of that round: every byte is on the disk here before it is used |
| sent | Written before the first upload. Without it the machine has made nothing |
| ending | The machine was told to end its work: it takes no pictures any more |
| proven | Every result of the machine is on this PC, and nothing works there any more |
| void | The step failed: pictures the model could not caption are asked again by a Resume |

What a machine sends is never trusted: its size is limited, its ids count only when they are in round-<n>.json, and no name
of a file comes from it. No Qt here."""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import quote

from . import config, filelock, vast
from . import rulz_job as rj
from .lazy_requests import requests

BASE = "https://console.vast.ai"
PAGE, PAGES = 25, 200  # of vast.ai's list of machines
RENT_TIMEOUT = 90
RESTING = ("exited", "stopped", "offline", "inactive")  # what vast.ai reports for a machine at rest
SETTLED = ("stopped", "deleted", "none")
RESERVE = 1800  # seconds between the end of the approved hours and the machine's own timer
RESTART_S = 1800  # seconds a machine runs that the user has started again
BEAT = 10.0  # seconds between two looks
SEARCH = 600.0  # seconds vast.ai's list is searched for a machine nobody knows to exist
SEARCH_EVERY = 30.0
GONE_AFTER = 60.0  # seconds between two whole lists without a machine before it counts as deleted
STOP_AGAIN = 120.0  # seconds between two stops, or two deletes, of the same machine
STOP_NOTE = "stop.json"  # in .work of the step: {"key", "at"}, when this job was first stopped
SLOW_NOTE = "slow.json"  # in .work of the step: {"machines": [{"key", "machine", "host"}]}, those that downloaded too slowly
DELETE_BY = 1140.0  # seconds after that until a delete is given up for a stop: the runner waits 30 minutes in all
STOP_WAIT = 540.0  # seconds a stop may take
END_WAIT = 1200.0  # seconds for the captions to come here and be proven, and again for the delete
CLOCK = 60.0  # seconds this PC's clock may be set back by without a word
MAX_RESULT = 256_000  # bytes per picture (vast_engine.VastEngine.MAX_RESULT_BYTES): a caption is a few KB
ROUNDS = 20  # at most on one machine
KEY = re.compile(r"rulz-flow-[0-9a-f]{16}")
FIELDS = ("label", "state", "instance", "gpu", "pricePerHour", "diskPerDay", "mostTraffic", "startedAt", "timerEndsAt")
NO_KEY = ("There is no vast.ai key on this PC that a workflow can use. Save it in the RulZ AI Tools launcher (Settings, "
          "vast.ai API key).")

now = time.time  # the wall clock, for what a machine's timer says
clock = time.monotonic  # for waits


def pause(job: rj.Job, seconds: float) -> None:
    job.wait(seconds)


def connect(host, port, known_hosts):
    return vast.Remote(host, port, known_hosts)


def log(text) -> None:
    print(f"rental: {config.SECRET_ARGS.sub(r'***', str(text))[:2000]}", file=sys.stderr, flush=True)


# ---- vast.ai ----------------------------------------------------------------------------------------------------------


class NoAnswer(Exception):
    """vast.ai did not answer, or not in a way that can be relied on. `refused`: it does not accept the key."""

    def __init__(self, message: str, refused: bool = False):
        super().__init__(message)
        self.refused = refused


def number(v) -> float | None:
    """A number of vast.ai's that is finite and not below 0, else None."""
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            return None
    return float(v) if type(v) in (int, float) and 0 <= v < float("inf") else None


def whole(v) -> int | None:
    """An id of vast.ai's: a whole number above 0, else None."""
    if isinstance(v, str) and v.isascii() and v.isdigit() and len(v) < 16:
        v = int(v)
    return v if type(v) is int and 0 < v <= 10 ** 15 else None


def text(v, most: int = 200) -> str:
    return v.strip()[:most] if isinstance(v, str) else ""


class Row:
    """One machine in vast.ai's list."""

    def __init__(self, raw: dict):
        self.id = whole(raw.get("id"))
        self.label = text(raw.get("label"))
        self.actual, self.intended = text(raw.get("actual_status")).lower(), text(raw.get("intended_status")).lower()
        self.price = number(raw.get("dph_total"))
        self.storage = storage_per_hour(raw, number(raw.get("disk_space")))
        self.host, self.port = raw.get("ssh_host"), whole(raw.get("ssh_port"))

    @property
    def rests(self) -> bool:
        """Known to be stopped. One that is meant to run waits for its card, and costs its price once it has it."""
        return self.actual in RESTING and self.intended != "running"


def storage_per_hour(raw: dict, disk_gb: float | None) -> float | None:
    """What the disk costs per hour, None when vast.ai does not say."""
    total, month = number(raw.get("storage_total_cost")), number(raw.get("storage_cost"))
    if total is not None:
        return total
    return month * disk_gb / 730 if month is not None and disk_gb else None


class Account:
    """The vast.ai account. The key goes in a header only, and no message or log line has it."""

    def __init__(self, key: str):
        self.key = key
        self._who: int | None = None

    @property
    def mark(self) -> str:
        """Tells two keys apart without giving one away."""
        return hashlib.sha256(b"rulz-captioner-rental:" + self.key.encode("utf-8")).hexdigest()[:16]

    def call(self, method: str, path: str, body=None, timeout: float = 30) -> tuple[int | None, dict | list | None]:
        """(status, JSON), each None when there is none. Sent once, whatever happens."""
        try:
            r = requests.request(method, BASE + path, json=body, timeout=timeout, allow_redirects=False,
                                 headers={"Authorization": "Bearer " + self.key, "Accept": "application/json"})
            status = r.status_code
        except Exception as e:  # noqa: BLE001 - (its text may have the address)
            log(f"vast.ai did not answer {method} {path.split('?')[0]} ({type(e).__name__})")
            return None, None
        try:
            return status, r.json()
        except Exception:  # noqa: BLE001
            return status, None

    def read(self, method: str, path: str, body=None, timeout: float = 30):
        status, data = self.call(method, path, body, timeout)
        if status in (401, 403):
            raise NoAnswer("vast.ai refuses the key of this PC", refused=True)
        if status != 200 or data is None:
            raise NoAnswer("vast.ai does not answer" if status is None else f"vast.ai answered {status}")
        return data

    def machines(self) -> list[Row]:
        """Every machine of the account. Raises NoAnswer unless the list is whole: what is not on it counts as gone."""
        found, token = {}, ""
        for _ in range(PAGES):
            data = self.read("GET", f"/api/v1/instances/?limit={PAGE}" + (f"&after_token={token}" if token else ""))
            rows = data.get("instances") if isinstance(data, dict) else data
            if not isinstance(rows, list):
                raise NoAnswer("vast.ai sent a list of machines that cannot be read")
            for raw in rows:
                row = Row(raw) if isinstance(raw, dict) else None
                if row is None or row.id is None:  # (it might be a machine that costs money)
                    raise NoAnswer("vast.ai sent a machine without a number")
                found[row.id] = row
            nxt = data.get("next_token") if isinstance(data, dict) else None
            if not nxt:
                total = data.get("total_instances") if isinstance(data, dict) else None
                if type(total) in (int, float) and total != len(found):
                    raise NoAnswer("vast.ai's list of machines is not whole")
                return list(found.values())
            nxt = quote(str(nxt)[:4000], safe="")
            if nxt == token:
                break
            token = nxt
        raise NoAnswer("vast.ai's list of machines does not end")

    def offers(self, query: dict) -> list[dict]:
        data = self.read("POST", "/api/v0/bundles/", query)
        rows = data.get("offers") if isinstance(data, dict) else data
        rows = [rows] if isinstance(rows, dict) else rows
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    def rent(self, offer: int, payload: dict) -> tuple[str, int | None]:
        """Sends the rent, once. ("rented", number), ("refused", None) only when vast.ai says so itself, else
        ("unclear", None): the machine may exist."""
        status, data = self.call("PUT", f"/api/v0/asks/{int(offer)}/", payload, RENT_TIMEOUT)
        said = data if isinstance(data, dict) else {}
        if status is not None and 400 <= status < 500 and status != 408 and isinstance(data, dict):
            log(f"vast.ai refused the rent ({status})")
            return "refused", None
        if status == 200 and said.get("success") is False:
            log("vast.ai refused the rent")
            return "refused", None
        new = whole(said.get("new_contract"))
        if status == 200 and said.get("success") is True and new is not None:
            return "rented", new
        log(f"vast.ai's answer to the rent was not clear ({status})")
        return "unclear", None

    def stop(self, instance: int) -> bool:
        """Whether vast.ai took the request; what became of it only its list says."""
        status, _ = self.call("PUT", f"/api/v0/instances/{int(instance)}/", {"state": "stopped"})
        log(f"asked vast.ai to stop machine {int(instance)}: {status}")
        return status is not None and status < 500 and status != 429

    def delete(self, instance: int) -> None:
        status, _ = self.call("DELETE", f"/api/v0/instances/{int(instance)}/")
        log(f"asked vast.ai to delete machine {int(instance)}: {status}")

    def user(self) -> None:
        data = self.read("GET", "/api/v0/users/current/", timeout=15)
        self._who = whole(data.get("id")) if isinstance(data, dict) else None

    def who(self) -> int | None:
        """The number of the account, the same for every key of it. None while it is not known."""
        if self._who is None:
            try:
                self.user()
            except NoAnswer as e:
                log(e)
        return self._who

    def ssh_keys(self) -> list[str]:
        data = self.read("GET", "/api/v0/ssh/", timeout=15)
        rows = data if isinstance(data, list) else data.get("keys") or data.get("ssh_keys") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            raise NoAnswer("vast.ai sent a list of ssh keys that cannot be read")
        keys = [r if isinstance(r, str) else (r.get("key") or r.get("public_key")) if isinstance(r, dict) else None for r in rows]
        return [k.strip() for k in keys if isinstance(k, str) and k.strip()]


# ---- the folder of a rental on this PC -----------------------------------------------------------------------------------


def root() -> Path:
    return config.APP_DIR / "workflow_rentals"


class Round:
    """Pictures that were sent to a machine together. The first round of a machine is what setup.sh starts, in REMOTE itself;
    a later one has its own folder there (r2, r3, ...), for the model server that still runs."""

    def __init__(self, n: int, phase: str, ids: dict[str, str]):
        self.n, self.phase, self.ids = n, phase, ids
        self.folder = "" if n == 1 else f"r{n}"
        self.there = f"{self.folder}/results.jsonl" if self.folder else "results.jsonl"  # on the machine
        self.journal = f"results-{n}.jsonl"  # on this PC

    @property
    def most(self) -> int:
        """The most bytes its results may have."""
        return len(self.ids) * MAX_RESULT + 1_000_000


class Folder:
    def __init__(self, key: str):
        if not KEY.fullmatch(key):
            raise ValueError("not a start key")
        self.key, self.path = key, root() / key
        self._lock = None

    # -- one command at a time
    def take(self) -> "Folder":
        """Holds the folder until this command ends. JobError busy while another command has it, also when nobody can tell."""
        if self._lock is not None:
            return self
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            self._lock = filelock.take(self.path / "lock")
        except (OSError, filelock.Held):
            self._lock = None
        if self._lock is None:
            raise rj.JobError("busy", "Another command of the Captioner still works with the rented machine.", retry=True)
        return self

    def let_go(self) -> None:
        filelock.release(self._lock)
        self._lock = None

    def remove(self) -> None:
        """Nothing in it is needed any more."""
        self.let_go()
        shutil.rmtree(self.path, ignore_errors=True)

    # -- small files
    def read(self, name: str) -> dict:
        try:
            data = rj._read_json(self.path / name, 64 * 1024 * 1024)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def write(self, name: str, data) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        rj._write_file(self.path / name, (rj._dump(data) + "\n").encode("utf-8"))

    def has(self, name: str) -> bool:
        """A mark that cannot be looked at counts as there."""
        try:
            os.stat(self.path / name)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return True

    def drop(self, name: str) -> None:
        try:
            rj._steady(lambda: (self.path / name).unlink(missing_ok=True))
        except OSError as e:
            log(f"{name} could not be removed: {type(e).__name__}")

    @property
    def rental(self) -> dict | None:
        r = self.read("rental.json").get("rental")
        return dict(r) if isinstance(r, dict) and r.get("key") == self.key and rj._rental_ok(r) else None

    @property
    def nothing_made(self) -> bool:
        """The machine cannot have a result: this PC has the whole story of it, and never sent it a picture."""
        return self.rental is not None and not self.has("sent")

    @property
    def has_captions(self) -> bool:
        """A result of the machine is on this PC. True also when that cannot be read."""
        try:
            return any(self.results(r) for r in self.rounds())
        except (rj.JobError, OSError):
            return True

    # -- rounds and their results
    def rounds(self) -> list[Round]:
        out = []
        for n in range(1, ROUNDS + 1):
            if not self.has(f"round-{n}.json"):
                break
            data = self.read(f"round-{n}.json")
            ids = data.get("ids")
            if data.get("phase") not in ("first", "again") or not isinstance(ids, dict) or not ids:
                raise rj.JobError("failed", "The Captioner's own record of what the rented machine was sent cannot be read.",
                                  retry=True)
            out.append(Round(n, data["phase"], ids))
        return out

    def new_round(self, phase: str, ids: dict[str, str]) -> Round:
        n = len(self.rounds()) + 1
        if n > ROUNDS:
            raise rj.JobError("failed", "The rented machine was sent pictures too many times.")
        self.write(f"round-{n}.json", {"phase": phase, "ids": ids})
        return Round(n, phase, ids)

    def results(self, r: Round) -> bytes:
        """The whole lines of a round that are here. A line that was cut off here (the PC went off) is cut away."""
        path = self.path / r.journal
        try:
            data = rj._steady(path.read_bytes)
        except FileNotFoundError:
            return b""
        good = vast.complete_lines(data)
        if len(good) < len(data):
            with rj._steady(lambda: open(path, "r+b")) as f:
                f.truncate(len(good))
                f.flush()
                os.fsync(f.fileno())
        return good

    def add(self, r: Round, data: bytes) -> None:
        """On the disk before anything is done with it."""
        with rj._steady(lambda: open(self.path / r.journal, "ab")) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())


def over_with(out: str, key: str) -> bool:
    """The step in the folder `out` needs the results of this rental no more: it is done, or it is gone, or it does not list
    the rental any more. False when that cannot be read (its drive is not there)."""
    path = Path(out)
    try:
        if not out or not path.is_absolute() or not Path(path.anchor).exists():
            return False
        if (path / "result.json").exists():
            return True
        try:
            data = rj._read_json(path / "job.json", 8 * 1024 * 1024)
        except FileNotFoundError:
            return True
        return isinstance(data, dict) and isinstance(data.get("rentals"), list) and data.get("key") != key and all(
            isinstance(r, dict) and r.get("key") != key for r in data["rentals"])
    except (OSError, ValueError):
        return False


def tidy(folder: Folder) -> None:
    """Removes the folder of a machine that does not exist any more, unless its step still needs the captions in it."""
    data = folder.read("rental.json")
    if (not data and not folder.has("rental.json")) or (data and over_with(str(data.get("out") or ""), folder.key)):
        folder.remove()


def sweep() -> None:
    """Removes the folders of machines that are gone and whose step needs nothing of them any more."""
    try:
        names = [p.name for p in root().iterdir() if KEY.fullmatch(p.name)]
    except OSError:
        return
    for name in names:
        f = Folder(name)
        r = f.rental
        if r is None:  # (never recorded, so never rented: a command was killed there)
            try:
                if now() - f.path.stat().st_mtime < 86400 or f.read("rental.json").get("rental") is not None:
                    continue
            except OSError:
                continue
        elif r["state"] not in ("deleted", "none") or not over_with(str(f.read("rental.json").get("out") or ""), name):
            continue
        try:
            f.take().remove()
        except rj.JobError:
            pass


# ---- what is run on the machine ------------------------------------------------------------------------------------------
# Each is one ssh command. They are safe to send again after a dropped connection: a lock there (`unpack.lock`) lets one at a
# time work, and a mark says what was done. Once HALT was there (`closed`) nothing is started any more.
#
# SETUP and unpack() let go of the lock before the shell they start in the background is there. So setup.sh and go.sh look for
# `closed` as their first act (UNLESS_CLOSED), and HALT makes `closed` before it looks for processes: a script that began before
# that is seen by HALT, and one that begins after it sees `closed` and ends. One of the two always sees the other.

HOME = vast.REMOTE
UNLESS_CLOSED = f"[ ! -f {HOME}/closed ]||exit 0\n"
SETUP = (f"mkdir -p {HOME}&&cd {HOME}&&touch hb&&flock -o -w 60 unpack.lock sh -c '[ ! -f closed ]||exit 3;"
         "[ -f setup.started ]||{ mv -f setup.new setup.sh&&touch setup.started&&"
         "(setsid nohup bash setup.sh>setup.out 2>&1 </dev/null &); }'")
HALT = (f"cd {HOME}||exit 9;touch hb;flock -o -w 60 unpack.lock touch closed||{{ echo '@K 0';exit; }};"
        "p=$(cat setup.pid 2>/dev/null);case \"$p\" in ''|*[!0-9]*) p=;;esac;"  # (after a restart it is another program's)
        "tr '\\0' '\\n' </proc/${p:-0}/cmdline 2>/dev/null|grep -qxE 'setup[.]sh|r[0-9]+/go[.]sh'||p=;"
        "live(){ grep -qzxE 'runner[.]py|setup[.]sh|r[0-9]+/go[.]sh' /proc/[0-9]*/cmdline 2>/dev/null; };"
        "[ -z \"$p\" ]||kill -TERM -- -$p 2>/dev/null;i=0;"
        "while live&&[ $i -lt 40 ];do i=$((i+1));[ $i != 20 ]||[ -z \"$p\" ]||kill -KILL -- -$p 2>/dev/null;sleep 0.5;done;"
        "live&&echo '@K 0'||echo '@K 1'")


LOADS = ("llama.tgz", "cudart-llama.tgz", "model.gguf", "mmproj.gguf")  # what vast.py's setup downloads, in this order
# How many bytes of each are there, and whether a download goes on just now: between two tries and while a .tgz is unpacked none
# does. (No `du`: what was unpacked would count.)
SIZES = (f"cd {HOME}||exit 9;for f in {' '.join(LOADS)};do printf '@Z %s %s\\n' $f \"$(stat -c%s $f 2>/dev/null)\";done;"
         "grep -qx curl /proc/[0-9]*/comm 2>/dev/null&&echo '@Q 1'||echo '@Q 0';echo @E")


def read_sizes(out: bytes) -> tuple[dict[str, int], bool] | None:
    """({name: bytes} of the files that are there, whether one is being downloaded), None when the answer is not whole."""
    lines = out.decode("ascii", "replace").splitlines()
    said = [x[3:].split(" ") for x in lines if x.startswith("@Z ")]
    loads = [x[3:] for x in lines if x.startswith("@Q ")]
    if "@E" not in lines or [x[0] for x in said] != list(LOADS) or loads not in (["0"], ["1"]):
        return None
    if any(len(x) != 2 or not re.fullmatch(r"[0-9]{0,15}", x[1]) for x in said):
        return None
    return {name: int(n) for name, n in said if n}, loads == ["1"]


def unpack(r: Round) -> str:
    """Unpacks the upload of a round, whole or not at all. The first one starts with that: setup.sh waits for `ready`."""
    d = r.folder
    if not d:
        return (f"cd {HOME}&&{{ [ -f ready ]||flock -o -w 240 unpack.lock sh -c '[ ! -f closed ]||exit 3;[ -f ready ]||"
                "{ tar -xf upload.tar&&touch hb ready&&rm -f upload.tar; }'; }")
    # (the watchdog looks at `status` and setup.pid in HOME: go.sh takes both over, so an idle machine is not stopped while
    # it still captions)
    return (f"cd {HOME}&&flock -o -w 240 unpack.lock sh -c '[ ! -f closed ]||exit 3;[ -f {d}/ready ]||"
            f"{{ tar -xf upload.tar&&ln -sfn ../images {d}/images&&ln -sf ../server.log ../server.pid {d}/&&"
            f"touch hb {d}/ready&&rm -f upload.tar; }}&&{{ [ -f {d}/started ]||{{ echo running>status&&touch {d}/started&&"
            f"(setsid nohup bash {d}/go.sh>{d}/go.out 2>&1 </dev/null &); }}; }}'")


def go_script(r: Round) -> str:
    """go.sh of a later round: the same runner, in the round's own folder."""
    return (UNLESS_CLOSED +
            f"cd {HOME}/{r.folder}||exit 1;echo $$>../setup.pid\n"
            f"export CAP_DIR={HOME}/{r.folder}\n"
            "python3 runner.py>>runner.log 2>&1\n"
            "grep -qxE 'done|failed' status 2>/dev/null||{ echo \"The runner stopped: $(tail -n 3 runner.log|tr '\\n' ' ')\""
            ">message;echo failed>status; }\n"
            "echo done>../status\n")


def proof(sizes: dict[str, int]) -> str:
    """Lists every results file on the machine. For each one that is known here ({its name: bytes that are here}) also the
    SHA-256 of that many bytes and how many whole lines come after them."""
    known = "".join(f"[ ! -f {name} ]||printf '@H {name} %s %s\\n' \"$(head -c {int(n)} {name}|sha256sum|cut -c1-64)\" "
                    f"\"$(tail -c +{int(n) + 1} {name}|tr -cd '\\n'|wc -c)\";" for name, n in sizes.items())
    return (f"cd {HOME}||exit 9;touch hb;find . -path ./eng -prune -o -name '*.jsonl' -print 2>/dev/null|head -n 100|"
            "while IFS= read -r f;do printf '@F %s\\n' \"$(printf %s \"${f#./}\"|tr -cd '!-~'|head -c 100)\";done;"
            + known + "echo @E")


def unproven(out: bytes, here: dict[str, str]) -> list[str] | None:
    """What the machine has that is not on this PC, by its answer to proof(). `here`: {name there: SHA-256 of what is here,
    or "" for nothing}. [] when everything is here. None: the answer is not whole."""
    lines = out.decode("ascii", "replace").splitlines()
    if "@E" not in lines:
        return None
    found = [x[3:] for x in lines if x.startswith("@F ")]
    said = [x[3:].split() for x in lines if x.startswith("@H ")]
    bad = []
    for name in dict.fromkeys(found):
        if name not in here or found.count(name) != 1:
            bad.append(re.sub(r"[^A-Za-z0-9._/-]", "_", name)[:100] or "a file without a name")
    for name, sha in here.items():
        mine = [s for s in said if s and s[0] == name]
        if name not in found:
            if sha:
                bad.append(name)
        elif len(mine) != 1 or len(mine[0]) != 3 or mine[0][2] != "0" or mine[0][1] != (sha or hashlib.sha256(b"").hexdigest()):
            bad.append(name)
    return list(dict.fromkeys(bad))


class Machine:
    """The way to one rented machine. Nothing here raises for a machine that does not answer: it gives None."""

    def __init__(self, rentals: "Rentals", key: str):
        self.r, self.key, self.folder = rentals, key, rentals.folder(key)
        self.remote, self.at = None, None
        self.have: dict[int, int] = {}  # round -> bytes that are here

    def address(self, row: Row | None) -> bool:
        """Takes the address vast.ai gives. False when it gives none yet."""
        if row is None or row.actual != "running" or not row.host or not row.port:
            return False
        if self.at != (row.host, row.port):
            try:
                self.remote = connect(row.host, row.port, self.folder.path / "known_hosts")
            except ValueError as e:
                log(e)
                return False
            self.at = (row.host, row.port)
        return True

    def _cut(self) -> bool:
        job = self.r.job
        return not job._ending and (job.stopping or job.let_go)

    def ssh(self, command: str, timeout: float = 60) -> bytes | None:
        """The output of a command that ended well, else None."""
        if self.remote is None:
            return None
        code, out, err = self.remote.ssh(command, timeout=timeout, cancel=self._cut)
        self.r.job.check_stop()
        if code != 0:
            log(f"ssh ended with {code}: {err.decode('utf-8', 'replace').strip()[-300:]}")
            return None
        return out

    def put(self, path: Path, name: str, timeout: float) -> bool:
        if self.remote is None:
            return False
        code, _, err = self.remote.put(path, f"{HOME}/{name}", timeout=timeout, cancel=self._cut)
        self.r.job.check_stop()
        if code != 0:
            log(f"scp ended with {code}: {err.decode('utf-8', 'replace').strip()[-300:]}")
        return code == 0

    def poll(self, r: Round | None = None, folder: str = "") -> tuple[dict, bytes] | None:
        """One look: what the machine says, and the new whole lines of a round's results, which are on the disk here
        already: whoever asks for them must take them, they come once. Without a round only what the machine says, of the
        round in `folder`. It is also the sign of life its watchdog waits for."""
        if r is not None and r.n not in self.have:
            self.have[r.n] = len(self.folder.results(r))
        at = self.have[r.n] if r is not None else None
        out = self.ssh(vast.poll_command(at, r.folder if r is not None else folder, timer=True), 120)
        fields, chunk = vast.parse_poll(out) if out is not None else (None, b"")
        if fields is None:
            return None
        self.r.timer(self.key, fields)
        lines = vast.complete_lines(chunk) if r is not None else b""
        if r is not None and (at + len(lines) > r.most or (len(chunk) > MAX_RESULT * 2 and not lines)):
            raise rj.JobError("failed", "The rented machine sent far more than captions, so its work was ended.", retry=True)
        if lines:
            self.folder.add(r, lines)
            self.have[r.n] += len(lines)
        return fields, lines

    def sizes(self) -> tuple[dict[str, int], bool] | None:
        """What of the model is there while the machine downloads it, see read_sizes(). None: not known."""
        out = self.ssh(SIZES, 30)
        return None if out is None else read_sizes(out)

    def prove(self) -> list[str] | None:
        """Ends the work on the machine, brings the last captions here and compares. [] and the mark `proven` when every
        result is on this PC; the names of those that are not; None when the machine did not answer all of it."""
        self.folder.write("ending", {})  # (nothing can be started there any more, also by a command that comes later)
        out = self.ssh(HALT, 150)
        if out is None or b"@K 1" not in out.splitlines():
            return None
        rounds = self.folder.rounds()
        for r in rounds:
            while True:
                got = self.poll(r)
                if got is None:
                    return None
                if not got[1]:
                    break
        sizes, here = {}, {}
        for r in rounds:
            data = self.folder.results(r)
            sizes[r.there], here[r.there] = len(data), hashlib.sha256(data).hexdigest() if data else ""
        out = self.ssh(proof(sizes), 300)
        bad = None if out is None else unproven(out, here)
        if bad == []:
            self.folder.write("proven", {"files": {name: [sizes[name], here[name]] for name in sizes}})
        return bad


# ---- the rentals of a command --------------------------------------------------------------------------------------------


def stopped_at(job: rj.Job) -> float:
    """When this job was first stopped. Written down: a command that was killed and started again does not begin anew. A time
    that is still to come (the clock was set back) says nothing: then the time for a delete counts as used up."""
    t = now()
    try:
        data = rj._read_json(job.out / ".work" / STOP_NOTE, 4096)
        at = data.get("at") if isinstance(data, dict) and data.get("key") == job.long.key else None
    except (OSError, ValueError):
        at = None
    if type(at) in (int, float):
        return min(at, t) if at <= t + CLOCK else t - DELETE_BY
    try:
        rj._write_file(job.work / STOP_NOTE, rj._dump({"key": job.long.key, "at": t}).encode())
    except OSError as e:
        log(f"the time of the Stop could not be written: {type(e).__name__}")
    return t


def resumed(job: rj.Job) -> None:
    """The step goes on: an earlier Stop does not count for the next one."""
    try:
        (job.out / ".work" / STOP_NOTE).unlink(missing_ok=True)
    except OSError as e:
        log(f"the time of an earlier Stop could not be removed: {type(e).__name__}")


def slow_ones(job: rj.Job) -> list[dict]:
    """The machines this step found too slow, by an earlier start of it too: {"key", "machine", "host"}, `host` None when vast.ai
    did not say. A list that cannot be read is empty: then they are measured again."""
    if getattr(job, "_slow", None) is None:
        try:
            data = rj._read_json(job.out / ".work" / SLOW_NOTE, 1024 * 1024)
        except (OSError, ValueError):
            data = None
        rows = data.get("machines") if isinstance(data, dict) else None
        job._slow = [{"key": x["key"], "machine": whole(x.get("machine")), "host": whole(x.get("host"))}
                     for x in (rows if isinstance(rows, list) else ()) if isinstance(x, dict) and isinstance(x.get("key"), str)]
    return job._slow


def is_slow(job: rj.Job, key: str) -> bool:
    return any(x["key"] == key for x in slow_ones(job))


def add_slow(job: rj.Job, key: str, machine, host) -> None:
    """Written down before the machine is ended. When that fails this command knows it all the same."""
    if not is_slow(job, key):
        slow_ones(job).append({"key": key, "machine": whole(machine), "host": whole(host)})
    try:
        rj._write_file(job.work / SLOW_NOTE, rj._dump({"machines": slow_ones(job)}).encode())
    except OSError as e:
        log(f"the list of slow machines could not be written: {type(e).__name__}")


def rentals(job: rj.Job) -> "Rentals":
    """The one Rentals of this command: run() and end() share it, and so the locks it holds."""
    if getattr(job, "_rentals", None) is None:
        job._rentals = Rentals(job)
    return job._rentals


def worst(errors: list[rj.JobError]) -> rj.JobError:
    """Of several errors the one to tell: a machine that may run says more."""
    order = ("rental-left", "rental-unclear")
    return min(errors, key=lambda e: order.index(e.code) if e.code in order else len(order))


class Rentals:
    """A drive that is full must not keep a machine running. While machines are looked at or ended, what job.json cannot take
    is kept here (`unsaved`) and tried again; no `rental` line is printed for it, and the command does not end well with it
    (recorded()). Everywhere else such an error is raised, so that nothing new is begun."""

    def __init__(self, job: rj.Job):
        self.job = job
        self._folders: dict[str, Folder] = {}
        self._account: Account | None = None
        self._absent: dict[str, float] = {}  # rentals the last whole list did not show, and since when
        self._seen: set[str] = set()  # rentals that a list of the key of this PC has shown
        self._told: set[str] = set()  # rentals whose machine this command has told to stop
        self.unsaved: dict[str, dict] = {}  # what is known of a rental, and job.json does not have
        self.unsent: set[str] = set()  # rented by this command, which then could not go on: nothing was sent to it
        self.no_job = False  # (rental-end) job.json could not be made
        self._anyhow = 0

    # -- what is known

    def known(self, key: str) -> dict | None:
        """The rental as this command's job.json has it, or should have it."""
        r = self.unsaved.get(key)
        return dict(r) if r is not None else next((r for r in self.job.long.rentals if r["key"] == key), None)

    def keys(self) -> list[str]:
        """Every rental, also those that job.json does not have."""
        return list(dict.fromkeys([*(r["key"] for r in self.job.long.rentals), *self.unsaved]))

    @contextlib.contextmanager
    def anyhow(self):
        """For the end of machines: what cannot be written does not stop it."""
        self._anyhow += 1
        try:
            yield
        finally:
            self._anyhow -= 1

    def write(self, act) -> None:
        """Changes job.json in another way than note() does."""
        try:
            act()
        except OSError as e:
            if not self._anyhow:
                raise
            log(f"job.json could not be written: {type(e).__name__}")

    def recorded(self, key: str) -> None:
        """After the end of a machine: job.json has it too, else rental-left. The next command looks at the machine again."""
        if key in self.unsaved:
            with self.anyhow():
                self.note(key)
        if key in self.unsaved:
            r = self.known(key)
            what = {"deleted": "was deleted", "stopped": "is stopped"}.get(r["state"], "was looked at")
            raise rj.JobError("rental-left", f"The rented machine {r['instance'] or r['label']} {what}, but this PC could not "
                                             "write that down: its drive may be full. Make room on it and try again.", retry=True)

    def end_unrecorded(self, end) -> None:
        """After a Stop the shared part has the machines ended only while job.json shows an open job. When that could not be
        written, they are ended here: end() raises unless it is certain and written down."""
        if self.unsaved and self.job.stopping and not self.job.long.open:
            self.job._ending = True
            end()

    def folder(self, key: str) -> Folder:
        if key not in self._folders:
            self._folders[key] = Folder(key)
        return self._folders[key]

    def note(self, key: str, **changes) -> dict:
        """What changed of a rental: into job.json and to the runner, then into the rental's folder. An OSError when job.json
        cannot be written, but inside anyhow()."""
        old = self.known(key)
        if old is not None and key not in self.unsaved and all(old.get(k) == v for k, v in changes.items()):
            return old
        new = {**(old or {"key": key}), **changes}
        try:
            self._save(key, new)
            self.unsaved.pop(key, None)
        except OSError as e:
            if not self._anyhow:
                raise
            log(f"job.json could not take that the rental is {new['state']}: {type(e).__name__}")
            self.unsaved[key] = new
        self.copy(key)
        return new

    def _save(self, key: str, new: dict) -> None:
        long = self.job.long
        if self.no_job:
            long.ask()
            self.no_job = False
        if long.state == "ended" and new["state"] not in SETTLED:  # (it runs again: job.json cannot say that of an ended job)
            self.reopen()
        self.job.rental(key, **{k: new[k] for k in FIELDS})

    def copy(self, key: str) -> None:
        """The rental into its folder, for the command that comes later. job.json is the truth, so an error is only said. A
        folder that was lost gets no new record: it would look as if nothing had ever been sent to the machine."""
        f = self.folder(key)
        old = f.read("rental.json")
        if "out" not in old:
            return
        try:
            f.write("rental.json", {**old, "rental": {k: self.known(key)[k] for k in ("key", *FIELDS)}})
        except OSError as e:
            log(f"the record of the rental could not be written: {type(e).__name__}")

    def learn(self, key: str, said: dict | None) -> None:
        """Takes what another command wrote down of the same rental, where that says more: that it is gone (`deleted` and
        `none` are final) or which machine it is."""
        r = self.known(key)
        if said is not None and said["label"] == r["label"] and r["state"] not in ("deleted", "none") and (
                said["state"] in ("deleted", "none") or (r["instance"] is None and said["instance"] is not None)):
            with self.anyhow():
                self.note(key, **{k: said[k] for k in FIELDS})

    def reopen(self) -> None:
        """A machine of a job that was ended runs again: job.json cannot say that of an ended one."""
        long = self.job.long
        with long._lock:
            if long.state == "ended":
                long._save({**long.data, "state": "started"})

    def make_room(self) -> None:
        """Rents that vast.ai refused must not use up the places in job.json: with all of them taken the oldest `none` goes.
        The runner has read it as `none` by then; it needs no ending."""
        long = self.job.long
        with long._lock:
            found = long.rentals
            old = next((r for r in found if r["state"] == "none"), None)
            if len(found) >= rj.RENTALS_MAX and old is not None:
                long._save({**long.data, "rentals": [r for r in found if r is not old]})

    def timer(self, key: str, fields: dict) -> bool:
        """Takes what the machine says about its own timer: from then on it is `running`. The time only ever gets shorter, and
        is never more than its start script gives. False when the timer is not known to run."""
        d, c, r = fields.get("deadline"), fields.get("clock"), self.known(key)
        if not fields.get("watchdog") or d is None or c is None or not 0 < d - c <= self.most_left(key) + 120:
            return False
        at = int((now() + min(d - c, self.most_left(key))) * 1000)
        old = r["timerEndsAt"]
        # (each look reads it a little differently)
        if key in self.unsaved or r["state"] != "running" or old is None or old - at >= 60_000:
            self.note(key, state="running", timerEndsAt=at if old is None else min(at, old))
        return True

    def most_left(self, key: str) -> float:
        """The most seconds its own timer can be set to."""
        hours = number(self.folder(key).read("rental.json").get("hours"))
        return 168 * 3600 + RESERVE if hours is None else hours * 3600 + RESERVE

    def seconds_left(self, key: str) -> float | None:
        """Until the approved hours are over; the machine's own timer ends it RESERVE seconds later."""
        ends = (self.known(key) or {}).get("timerEndsAt")
        return None if ends is None else ends / 1000 - RESERVE - now()

    def price_text(self, key: str) -> str:
        r = self.known(key) or {}
        if r.get("state") == "deleted":
            return "The machine does not exist any more."
        disk = r.get("diskPerDay")
        return "Its disk still costs money until it is deleted." if disk is None else \
            f"Its disk costs ${disk:.2f} per day until it is deleted."

    # -- vast.ai

    @property
    def account(self) -> Account:
        if self._account is None:
            key, _ = vast.api_key({})  # (the key files every RulZ app shares, not the one saved in this app)
            if not key:
                raise NoAnswer(NO_KEY, refused=True)
            self._account = Account(key)
        return self._account

    def rows(self) -> list[Row] | None:
        """vast.ai's whole list, None when it cannot be had just now."""
        try:
            return self.account.machines()
        except NoAnswer as e:
            log(e)
            return None

    def other_key(self, key: str) -> bool:
        """This PC has a key of another vast.ai account than the machine was rented with, or may have: that the machine is not
        on its list says nothing. A new key of the same account is as good as the old one."""
        at = self.folder(key).read("rental.json")
        if not at.get("account") or at["account"] == self.account.mark or key in self._seen:
            return False
        user = whole(at.get("user"))
        return user is None or user != self.account.who()

    def look(self, key: str, settle: bool = True) -> tuple[str, Row | None]:
        """What vast.ai says about a rental: "unknown" (no whole list), "absent" (not on it, which says nothing yet, or nothing
        at all: other_key()), "gone" (not on two lists a while apart: `deleted`, which is final), "rests" or "up". What it says
        for certain is written down, and known here also when that fails. `settle`: whether `stopped` is written down."""
        with self.anyhow():
            return self._look(key, settle)

    def _look(self, key: str, settle: bool) -> tuple[str, Row | None]:
        r, rows = self.known(key), self.rows()
        if r["state"] == "deleted":
            return "gone", None
        if rows is None:
            return "unknown", None
        row = next((x for x in rows if (x.id == r["instance"] if r["instance"] is not None else x.label == r["label"])), None)
        if row is None:
            if r["instance"] is None:
                return "absent", None
            t = clock()
            first = self._absent.setdefault(key, t)
            if self.other_key(key):
                log("the key of vast.ai on this PC is not the one the machine was rented with")
                return "absent", None
            # (a machine that was never reached may be missing in the list for a while after the rent)
            if t - first >= GONE_AFTER and (r["timerEndsAt"] is not None or now() - (r["startedAt"] or 0) / 1000 >= SEARCH):
                self.note(key, state="deleted")
                return "gone", None
            return "absent", None
        self._absent.pop(key, None)
        self._seen.add(key)
        if r["instance"] is None:
            self.note(key, instance=row.id, state="starting")
        elif row.rests:
            # (a new machine may be shown at rest until it boots: it counts as stopped only once it was told to stop)
            if settle and (r["timerEndsAt"] is not None or key in self._told):
                self.note(key, state="stopped")
        elif r["state"] == "stopped":  # (the user started it again: it has RESTART_S from its start)
            self.note(key, state="running", timerEndsAt=int((now() + RESTART_S) * 1000))
        return "rests" if row.rests else "up", row

    def unclear(self, key: str):
        r = self.known(key)
        if r["state"] == "asked":
            with self.anyhow():
                self.note(key, state="unclear")
        raise rj.JobError("rental-unclear", "It is not known whether vast.ai rented a machine: its list shows none called "
                                            f"{r['label']}. Look at your instances on vast.ai. A Resume looks once more.")

    def adopt(self, key: str) -> None:
        """Looks for a machine whose rent was never answered, by its label, for ten minutes. rental-unclear when it is not
        there. The rent is never sent again."""
        began = clock()
        while self.known(key)["instance"] is None:
            self.look(key)
            if self.known(key)["instance"] is not None:
                break
            if clock() - began >= SEARCH:
                self.unclear(key)
            self.job.progress("Looking on vast.ai whether the machine was rented")
            pause(self.job, SEARCH_EVERY)
        if self.job.long.open:
            self.write(self.job.long.started)

    def see(self, key: str) -> str:
        """What vast.ai says about a machine, asked until it says something: `up`, `rests` or `gone`."""
        began = clock()
        while True:
            state, _ = self.look(key)
            if state in ("up", "rests", "gone"):
                return state
            if clock() - began >= SEARCH:
                self.left(key)
            self.job.progress("Looking for the rented machine on vast.ai")
            pause(self.job, SEARCH_EVERY)

    # -- the end of a machine

    def left(self, key: str):
        r = self.known(key) or {}
        raise rj.JobError("rental-left", f"The rented machine {r.get('instance') or r.get('label') or ''} may still be running: "
                                         "vast.ai did not confirm that it stopped. Look at your instances on vast.ai.",
                          retry=key in self.unsaved)

    def ending(self, key: str, most: float, delete: bool, anyway: bool = False) -> bool:
        """Stops or deletes a machine and waits until vast.ai's list says so. False when it does not within `most` seconds.
        `anyway`: the user wants it deleted whatever is on it. rental-left when the key of this PC cannot do that."""
        began, asked = clock(), None
        while True:
            state, _ = self.look(key)
            r = self.known(key)
            if state == "gone":
                return True
            # (one that was never known to run may be at rest only because it has not booted yet: it is told to stop first)
            if state == "rests" and not delete and (r["timerEndsAt"] is not None or key in self._told):
                return True
            if anyway and state == "absent" and self.other_key(key):
                raise rj.JobError("rental-left", "This PC now has another vast.ai key than the one the machine was rented with, so "
                                                 "it could not be deleted. Save that key again in the RulZ AI Tools launcher, or "
                                                 f"delete machine {r['instance']} on vast.ai's own page.")
            if state in ("up", "rests", "unknown") and (asked is None or clock() - asked >= STOP_AGAIN):
                asked = clock()
                try:
                    if delete:
                        self.account.delete(r["instance"])
                    elif self.account.stop(r["instance"]):
                        self._told.add(key)
                except NoAnswer as e:
                    log(e)
            if clock() - began >= most:
                return False
            self.job.progress("Deleting the rented machine" if delete else "Stopping the rented machine")
            pause(self.job, BEAT)

    def bring_home(self, key: str, most: float) -> list[str]:
        """Everything a running machine has made comes to this PC and is compared. The names of the results that are not
        proven to be here, [] when all are. What cannot be written here is not proven."""
        f = self.folder(key)
        if f.has("proven"):
            return []
        try:
            names = [r.journal for r in f.rounds()] or ["results-1.jsonl"]
        except rj.JobError as e:
            log(e)
            return ["results-1.jsonl"]
        if f.rental is None:
            return names
        m, began = Machine(self, key), clock()
        while True:
            state, row = self.look(key)
            if state in ("gone", "rests"):
                return names
            try:
                bad = m.prove() if m.address(row) else None
            except (rj.JobError, OSError) as e:
                log(f"{type(e).__name__}: {e}")
                return names
            if bad is not None:
                back = {r.there: r.journal for r in f.rounds()}
                return [back.get(name, name) for name in bad]
            if clock() - began >= most:
                return names
            self.job.progress("Making sure that every caption is on this PC")
            pause(self.job, BEAT)

    def finish(self, key: str, then: str, within: float = 2 * END_WAIT) -> list[str]:
        """Ends a machine as it was approved, and answers the names of the results that are not proven to be on this PC.
        `delete` only when there are none, else it is stopped. A machine this step found too slow, and that made nothing, is
        deleted also when `then` is `stop`. `within`: the seconds until a delete is given up for a stop.
        rental-left when vast.ai does not confirm the end, or when it could not be written down."""
        with self.anyhow():
            missing = self._finish(key, then, within)
        try:
            self.recorded(key)
        except rj.JobError:
            if missing:
                self.job.note(self.files_missing(key, missing), "warning")
            raise
        return missing

    def _finish(self, key: str, then: str, within: float) -> list[str]:
        began = clock()
        f = self.folder(key)
        if key in self.unsent:  # (there is nothing on it that anybody could want)
            then = "delete"
        if self.known(key)["state"] in ("deleted", "none") or self.look(key)[0] == "gone":
            return []
        # (one try to fetch them may take ten minutes more than it is given here, and a stop needs its time after a delete)
        missing = [] if f.nothing_made or key in self.unsent else self.bring_home(key, max(60.0, min(END_WAIT, within * 0.45)))
        if not missing and is_slow(self.job, key) and not f.has_captions:  # (it never had its model: its disk is worth nothing)
            then = "delete"
        gone = within - (clock() - began)
        if then == "delete" and not missing and gone > 0:
            if self.ending(key, gone, True):
                return []
            self.job.note("vast.ai did not confirm in time that the rented machine was deleted. It is stopped instead.", "warning")
        if not self.ending(key, STOP_WAIT, False):
            self.left(key)
        return missing

    def files_missing(self, key: str, names: list[str]) -> str:
        r = self.known(key) or {}
        what = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        if r.get("state") == "deleted":
            return f"Not every caption file of the rented machine is on this PC: {what}. The machine does not exist any more."
        return (f"Not every caption file of the rented machine is proven to be on this PC: {what}. The machine is stopped, not "
                f"deleted. {self.price_text(key)}")
