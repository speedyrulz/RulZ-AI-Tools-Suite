"""Orders, starts, limits and ends SaladCloud machines: everything here that costs money (docs/saladcloud-plan.md, "Phase 3 in
detail"). No screen uses it yet. It stands where rulz_market.Market stands for vast.ai, with its own folder.

A rental is a record: what is wanted (`want`: run, then stop, then gone; it never goes back) and where it is (`state`). It is
saved and flushed before every request that changes something. tick(), called every few seconds, compares each record with what
SaladCloud shows and does the next step, so a lost answer, a crash or a PC that was off all end in the same place: look, then
act. What ends the billing:

1. the app, when the run is over, on a click, or when the limit in dollars is reached;
2. SaladCloud's own schedule, for when this PC is off: it is set and read back before a start, and moved forward while
   the app runs, never past what the limit pays for.

An API key, or a text of SaladCloud's that could carry one, never gets into a record, a message or an exception.
Standard library only."""

from __future__ import annotations

import calendar
import contextlib
import email.utils
import http.client
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import rulz_salad
from rulz_ids import SALAD
from rulz_market import STOP_LIMIT, MarketError, _load_json, _save_json, _try_lock, num
from rulz_salad import SaladError, dict_of, mark, price_of
from rulztrainer import __version__
from rulztrainer.train_queue import QueueLock

log = logging.getLogger(__name__)

IMAGE = f"ghcr.io/speedyrulz/rulz-trainer-salad:{__version__}"
OWN_IMAGE = "/rulz-trainer-salad:"  # (in the name of every version of it)
PORTAL = "the SaladCloud Portal (portal.salad.com)"  # (without https: texts lose every web address on their way)
PRIORITIES = ("high", "medium", "low", "batch")
OTHER_MAKERS = re.compile(r"\b(AMD|Radeon|Instinct|RX ?\d{3,4}|MI ?\d{2,3}X?|Intel|Arc)\b", re.I)  # (the image has CUDA only)
WANTS = ("run", "stop", "gone")
ENDED = ("stopped", "gone")  # states in which a rental costs nothing and is left alone
TWO = f"Two projects have a group named {{name}}, and this app still looks after the other one. Stop this one in {PORTAL}."
STOPPED = ("stopped", "succeeded", "failed")  # what SaladCloud calls a group without machines
GB = 1024**3
START_WITHIN = 2 * 3600  # seconds after the click in which a machine may be started
STARTS = 3  # machines tried
NODE_WAIT = 1500  # seconds one gets to download the image and run (not billed; seen: 4 to 25 minutes and more)
START_SEEN = 600  # seconds in which a start must show, or it is sent again (its group has one machine at most)
ASK_WAIT = 600  # seconds a group whose order got no answer is looked for
WINDOW_HOURS = 8.0  # SaladCloud ends the machine this long after the app was last there
MOVE_EVERY = 1200  # seconds: SaladCloud's planned end is moved forward in steps of this, or a third of the window
REPEAT = 600  # and it is planned once more this long after
HOURS = 72  # and at this many full hours after that
LEAST = 900  # seconds that a limit must still pay for at a start
NEAR = 1800  # seconds before the limit at which it is said
QUIET = {
    True: (2, 10),
    False: (6, 60),
}  # (looks, seconds) without a machine that prove a stop: SaladCloud took it, or not
SETTLE = 900  # seconds after that in which a machine that shows up again is stopped too
MISSING = (3, 120)  # (looks, seconds) without the group in the project's list: it was deleted
EMPTY = (2, 20)  # a running group without a machine: SaladCloud took it away
MOST_MOVES = 20  # times that a run may go on on another machine, at most
MOVE_WAIT = 6 * 3600  # seconds in which another machine has to run (none of that is billed)
AT_ONCE = (3, 600)  # two machines that run at once: the old one can stay for a moment beside its replacement
UNSEEN = 300  # seconds without a usable answer before that is said
UNWATCHED = 600  # seconds in which this app did not look at all (it was closed, or another window hangs)
PRICE_EVERY = 600


# ---------------------------------------------------------------- the API


class Api(rulz_salad.Api):
    """rulz_salad's reads, stricter (an answer that is not a list is no empty list), and changes, each sent once. `ahead`:
    seconds SaladCloud's clock is ahead of this PC's, for its schedule; None until an answer gave it."""

    def __init__(self, key: str, organization: str, project: str, opener=None, sleep=time.sleep, wall=time.time):
        super().__init__(key, organization, project, opener, sleep)
        self.place, self.wall, self.ahead = (organization, project), wall, None
        self._send, self.open = self.open, self._timed

    def at(self, place) -> "Api":
        return self if tuple(place) == self.place else Api(self.key, *place, self._send, self.sleep, self.wall)

    def _timed(self, request, timeout):
        asked = self.wall()
        reply = self._send(request, timeout=timeout)
        took = self.wall() - asked
        said = email.utils.parsedate((getattr(reply, "headers", None) or {}).get("Date") or "")
        if (
            said and took >= 0
        ):  # (a slow answer counts only when nothing better is known, or this PC's clock was changed)
            ahead = calendar.timegm(said) - asked - took / 2
            if self.ahead is None or took < 5 or abs(ahead - self.ahead) > took / 2 + 2:
                self.ahead = ahead
        return reply

    def time(self) -> float:
        return self.wall() + (self.ahead or 0.0)

    def _rows(self, path: str, field: str) -> list[dict]:
        rows = self.get(path).get(field)
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise SaladError("SaladCloud gave an answer that this app cannot read.")
        return rows

    def instances(self, name: str) -> list[dict]:
        return self._rows(f"{self.groups}/{name}/instances", "instances")

    def list(self) -> list[dict]:
        return self._rows(self.groups, "items")

    def gpu_classes(self) -> list[dict]:
        return self._rows(f"{self.org}/gpu-classes", "items")

    def free(self, wanted: dict) -> dict:
        """How many machines SaladCloud counts for these GPUs and needs, by priority. (To be asked once in a while.)"""
        try:
            said = json.loads(self.change("POST", f"{self.org}/availability/sce-gpu-availability", wanted))
        except ValueError:
            raise MarketError("SaladCloud gave an answer that this app cannot read.", "network") from None
        found = {p: num(dict_of(said).get(f"available_gpu_{p}")) for p in PRIORITIES}
        return {p: int(n) for p, n in found.items() if n is not None and n >= 0}

    def change(self, method: str, path: str, body=None) -> bytes:
        """Sent once: the caller reads what became of it. MarketError `definite`: SaladCloud refused it."""
        kind = "application/merge-patch+json" if method == "PATCH" else "application/json"
        request = urllib.request.Request(
            rulz_salad.BASE + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Salad-Api-Key": self.key,
                "Accept": "application/json",
                "User-Agent": "rulz-ai-trainer",
                "Content-Type": kind,
            },
        )
        try:
            with self.open(request, timeout=30) as reply:
                return reply.read()
        except urllib.error.HTTPError as e:
            raise MarketError(
                f"SaladCloud answered HTTP {e.code}{self._why(e)}",
                "rate" if e.code == 429 else "auth" if e.code in (401, 403) else "client" if e.code < 500 else "server",
                e.code < 500 and e.code != 408,
                e.code,
            ) from None
        except (OSError, ValueError, http.client.HTTPException) as e:
            raise MarketError(f"SaladCloud gave no clear answer ({type(e).__name__}).", "network") from None

    def _why(self, error) -> str:
        """The reason in an error answer, which may repeat what was sent: never the keys."""
        try:
            said = json.loads(error.read())
            text = " ".join(str(said[k]) for k in ("title", "detail", "errors") if said.get(k))
        except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException):
            text = ""
        text = re.sub(r"ssh-\S+ \S+", "<ssh key>", text.replace(self.key, "<key>"))
        return f": {text[:300]}" if text else "."


def public_key(path: str | None = None) -> str:
    """The public half of the ssh key on this PC that goes into the machine, without its comment. ssh cannot ask for a
    passphrase later, so the key needs none, or ssh-agent must hold it. The same key as rulz_salad connects with."""
    path = path or os.environ.get("RULZ_SALAD_KEY")
    places = [Path(path)] if path else [Path.home() / ".ssh" / n for n in ("id_ed25519", "id_rsa")]
    private = next((p for p in places if p.is_file() and Path(f"{p}.pub").is_file()), None)
    if private is None:
        raise MarketError("No ssh key was found on this PC. Make one: ssh-keygen -t ed25519", "ssh", True)
    text = Path(f"{private}.pub").read_text(encoding="utf-8", errors="replace").strip()
    if not re.fullmatch(r"ssh-(ed25519|rsa) [A-Za-z0-9+/=]+( [^\r\n]*)?", text) or len(text) > 900:
        raise MarketError(
            f"{private.name}.pub is not an ssh key that SaladCloud takes: make an Ed25519 key.", "ssh", True
        )
    key = " ".join(text.split()[:2])

    def said(*command) -> str:
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                timeout=20,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""

    if key.split()[1] not in said("ssh-keygen", "-y", "-P", "", "-f", str(private)) + said("ssh-add", "-L"):
        raise MarketError(
            f"{private.name} has a passphrase and is not in ssh-agent, or does not belong to {private.name}.pub. "
            "Run ssh-add first.",
            "ssh",
            True,
        )
    return key


# ---------------------------------------------------------------- what is ordered


def _refuse(text: str, kind: str = "bad", **data):
    raise MarketError(text, kind, True, **data)


def _whole(raw: dict, name: str, default: int, low: int, high: int, what: str) -> int:
    value = num(raw.get(name, default))
    if value is None or value != int(value) or not low <= value <= high:
        _refuse(f"The {what} must be a whole number from {low} to {high}.")
    return int(value)


def trains(gpu: dict) -> bool:
    """Whether the image can train on this GPU class: one NVIDIA card. (Nothing but the name tells the maker.)"""
    name = str(gpu.get("name") or "")
    return bool(name) and (num(gpu.get("gpu_count")) or 1) == 1 and not OTHER_MAKERS.search(name)


def limits(gpus: list[dict]) -> dict:
    """{"cpu", "ram_gb", "disk_gb": [least, most]} that can be ordered with every one of these GPU classes."""
    out = {}
    for name, field, unit, low, high in (
        ("cpu", "vcpu", 1, 1, 16),
        ("ram_gb", "ram", 1024, 4, 60),
        ("disk_gb", "storage", GB, 20, 250),
    ):
        least = [math.ceil((num(g.get(f"min_{field}")) or 0) / unit) for g in gpus]
        most = [int((num(g.get(f"max_{field}")) or 0) / unit) or high for g in gpus]
        out[name] = [max([low, *least]), min([high, *most])]
    return out


def clean_spec(raw: dict, classes: list[dict]) -> dict:
    """The order in the one form that is kept, checked against the GPU classes that SaladCloud lists now."""
    known = {g.get("id"): g for g in classes if trains(g)}
    gpus = raw.get("gpus")
    if not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) and g in known for g in gpus):
        _refuse("Choose a GPU that SaladCloud lists and that this app can train on.")
    if raw.get("priority", "high") not in PRIORITIES:
        _refuse(f"The priority must be one of {', '.join(PRIORITIES)}.")
    countries = raw.get("countries") or []
    if not isinstance(countries, list) or not all(
        isinstance(c, str) and re.fullmatch(r"[a-zA-Z]{2}", c) for c in countries
    ):
        _refuse("A country is given by its two letters, such as us or de.")
    allowed = limits([known[g] for g in gpus])
    if any(low > high for low, high in allowed.values()):
        _refuse("These GPUs do not go together: SaladCloud has no size of machine that all of them allow.")

    def size(name: str, usual: int, what: str) -> int:
        low, high = allowed[name]
        return _whole(raw, name, min(max(usual, low), high), low, high, what)

    return {
        "gpus": sorted(set(gpus)),
        "priority": raw.get("priority", "high"),
        "cpu": size("cpu", 4, "number of CPUs"),
        "ram_gb": size("ram_gb", 24, "RAM in GB"),
        "disk_gb": size("disk_gb", 50, "disk in GB"),
        "countries": sorted({c.lower() for c in countries}),
    }


def group_body(name: str, spec: dict, image: str, key: str) -> dict:
    """Stopped and with one replica: creating it bills nothing."""
    body = {
        "name": name,
        "display_name": name,
        "autostart_policy": False,
        "restart_policy": "never",
        "replicas": 1,
        "container": {
            "image": image,
            "priority": spec["priority"],
            "environment_variables": {"RULZ_PUBKEY": key},
            "resources": {
                "cpu": spec["cpu"],
                "memory": spec["ram_gb"] * 1024,
                "gpu_classes": spec["gpus"],
                "shm_size": min(8, spec["ram_gb"] // 2) * 1024,
                "storage_amount": spec["disk_gb"] * GB,
            },
        },
    }
    return {**body, "country_codes": spec["countries"]} if spec["countries"] else body


def differs(group: dict, rec: dict) -> str:
    """What about a group is not as ordered, among the things that decide what it costs and when it runs."""
    container = dict_of(group.get("container"))
    resources, spec = dict_of(container.get("resources")), rec["spec"]
    seen = {
        "number of machines": (group.get("replicas"), 1),
        "automatic start": (group.get("autostart_policy"), False),
        "GPU": (sorted(resources.get("gpu_classes") or []), spec["gpus"]),
        "restart policy": (group.get("restart_policy"), "never"),
        "priority": (group.get("priority") or container.get("priority"), spec["priority"]),
    }
    return ", ".join(what for what, (got, want) in seen.items() if got != want)


def current_price(spec: dict, classes: list[dict]) -> float:
    price = price_of(
        {"container": {"resources": {"gpu_classes": spec["gpus"]}, "priority": spec["priority"]}}, classes
    )[1]
    if price is None:
        raise SaladError("SaladCloud shows no price for this GPU and priority.")
    return price


# ---------------------------------------------------------------- SaladCloud's own stop


def cron(at: float) -> str:
    """The minute `at` (seconds, UTC) of that date only: it comes back after a year, not each day."""
    t = time.gmtime(at)
    return f"{t.tm_min} {t.tm_hour} {t.tm_mday} {t.tm_mon} *"


def planned(end: float) -> list[dict]:
    """SaladCloud's own stop at `end`, and once more, should the first one fail (that may pass the limit by the price of REPEAT:
    an earlier first one would cut every run short instead). Then at every full hour for three days: a start that SaladCloud
    carries out only after `end`, with this PC off, would run without an end. (It takes 100 times at most.)"""
    hour = next_hour(end)
    times = {end, end + REPEAT, *(hour + n * 3600 for n in range(HOURS))}
    return [{"schedule": cron(at), "replicas": 0} for at in sorted(times)]


def next_hour(at: float) -> float:
    return at // 3600 * 3600 + 3600


def _plain(actions) -> list:
    """Scaling actions in one form, whatever the order, spaces or leading zeros of the answer."""
    return sorted(
        (
            [str(int(p)) if p.isdigit() else p for p in str(dict_of(a).get("schedule")).split()],
            str(dict_of(a).get("replicas")),
        )
        for a in actions or []
    )


def has_end(group: dict, end: float) -> bool:
    """The two fields with hyphens, as the API's spec writes them and as they ended a machine (its examples have underscores)."""
    return group.get("scheduled-scaling-enabled") is True and _plain(group.get("scaling-actions")) == _plain(
        planned(end)
    )


def clock(at: float) -> str:
    """For the user, in this PC's time zone."""
    return time.strftime("%H:%M", time.localtime(at))


def search_costs(rec: dict) -> str:
    """What it costs while a rental has no machine (`on`: how many ran at the last look)."""
    return "The old one is still listed as running, so it may still be billed." if rec["on"] else "That is not billed."


class Look:
    """What SaladCloud shows of one group. `kind`: seen, missing (its project's list does not have it), blind, refused."""

    def __init__(self, kind: str, group=None, rows=(), why: str = ""):
        self.kind, self.group, self.rows, self.why = kind, group or {}, list(rows), why
        self.status = str(dict_of(self.group.get("current_state")).get("status"))
        self.running = [r for r in self.rows if r.get("state") == "running"]
        # (SaladCloud's schedule leaves the status "running" with 0 replicas)
        self.off = (
            kind == "missing"
            or kind == "seen"
            and not self.rows
            and (self.group.get("replicas") == 0 or self.status in STOPPED)
        )


# ---------------------------------------------------------------- the market


class SaladMarket:
    """`api`: an Api for the project in the settings (default: from the environment). `public_key`: gives the ssh key that goes
    into the machine. `now`, `sleep`: replaced by tests."""

    def __init__(
        self,
        home: Path | None = None,
        api: Api | None = None,
        now=time.time,
        sleep=time.sleep,
        public_key=public_key,
        image: str = IMAGE,
    ):
        self.home = Path(home) if home else rulz_salad.HOME
        self.api, self.now, self.sleep, self.public_key, self.image = api, now, sleep, public_key, image
        self.lock = QueueLock(self.home / "rentals.json.lock", strict=True)
        self._turn = threading.Lock()
        self._apis: dict = {}
        self._events: list[dict] = []
        self._tried: dict = {}  # {id: when this window last looked}
        self._sent: dict[tuple, bool] = {}  # whether SaladCloud took the last stop that was sent, by machine and project
        self.answered: dict = {}  # {id: the time of SaladCloud's last usable answer, also when a full disk takes no record}
        self._troubled: dict = {}  # {id: the kind of error that was said}
        self._wanted: set = set()  # the clicks that could not be saved
        self._last: list[dict] = []  # the records as they were read last, for a stop while the file cannot be read

    # -------- files

    @property
    def path(self) -> Path:
        return self.home / "rentals.json"

    def _load(self) -> dict:
        data = _load_json(self.path, {}, strict=True)
        if not isinstance(data.setdefault("rentals", []), list):
            raise MarketError(f"{self.path} is not what this app wrote, so it is left alone.", "state")
        self._last = data["rentals"]
        return data

    def rentals(self) -> list[dict]:
        """Every record, with `open` (it may still cost money or needs a step) and `alert` (what the user must know now)."""
        with self.lock:
            rows = self._load()["rentals"]
        return [{**r, "open": r.get("state") not in ENDED, "alert": self._shown_alert(r)} for r in rows]

    def _shown_alert(self, rec: dict) -> str:
        alerts = list((rec.get("alerts") or {}).values())
        if rec.get("state") not in ENDED and rec.get("starts") and rec.get("seen") and not alerts:
            ago = self.now() + (rec.get("ahead") or 0) - rec["seen"]
            if ago > UNWATCHED:
                alerts = [f"This app last looked at {rec['label']} {round(ago / 60)} minutes ago."]
        return " ".join(alerts)

    def _record(self, rid: str) -> dict | None:
        with self.lock:
            return next((r for r in self._load()["rentals"] if r["id"] == rid), None)

    def _add(self, rec: dict) -> None:
        """Save a new record. One of its name that is still looked after stays: a click at the same moment made it."""
        with self.lock:
            data = self._load()
            old = next((r for r in data["rentals"] if r["id"] == rec["id"]), None)
            if old and self._needed(old):
                if mark(old["place"]) != mark(rec["place"]):
                    _refuse(TWO.format(name=rec["label"]), "refused")
                rec.clear()
                rec.update(old)
                return
            data["rentals"] = [r for r in data["rentals"] if r is not old] + [rec]
            _save_json(self.path, data)

    def _put(self, rec: dict, **change) -> None:
        """Save these fields, and take over what another window or a click changed. `want` only moves forward. `rec` has the
        change also when it could not be saved: what ends a machine does not wait for a full disk. MarketError "lost": the
        record is not there any more, or one of another project's group of that name."""
        try:
            with self.lock:
                data = self._load()
                r = next((r for r in data["rentals"] if r["id"] == rec["id"] and r["place"] == list(rec["place"])), None)
                if r is None:
                    raise MarketError(f"{SALAD.name(rec['id'])} is not in the app's list any more", "lost")
                if "want" in change:
                    change["want"] = max(change["want"], r["want"], key=WANTS.index)
                if any(r.get(k) != v for k, v in change.items()):
                    r.update(change)
                    _save_json(self.path, data)
                rec.clear()
                rec.update(r)
        except (OSError, MarketError):
            rec.update(change)
            raise

    @staticmethod
    def _click(rec: dict, want: str) -> str:
        """Names a click: two projects may have a group of the same name."""
        return f"rulz-stop-{SALAD.name(rec['id'])}-{rec.get('project') or mark(rec['place'])}-{want}"

    def _notes(self, rec: dict, want: str) -> list[Path]:
        """Empty files that stand for a click that rentals.json has no room for: every window of the app sees them."""
        folders = [self.home]
        with contextlib.suppress(OSError):  # (it looks for a folder that it can write to)
            folders.append(Path(tempfile.gettempdir()))
        return [folder / self._click(rec, want) for folder in folders]

    def _noted(self, rec: dict) -> str | None:
        """A click that is not in the record yet: "gone", "stop" or None."""
        for want in ("gone", "stop"):
            if self._click(rec, want) in self._wanted or any(p.exists() for p in self._notes(rec, want)):
                return want
        return None

    def _alert(self, rec: dict, kind: str, text: str = "") -> bool:
        """Set or take away one alert. True when it is new."""
        if rec["alerts"].get(kind, "") == text:
            return False
        new = kind not in rec["alerts"]
        self._put(rec, alerts={k: v for k, v in {**rec["alerts"], kind: text}.items() if v})
        return new and bool(text)

    def _event(self, rec: dict, event: str, text: str = "") -> None:
        self._events.append({"id": rec["id"], "send": rec["send"], "event": event, "text": text or rec["message"]})

    @contextlib.contextmanager
    def acting(self, wait: float = 0.0):
        """One window of the app acts at a time. Gives whether it is this one."""
        until, held = time.monotonic() + wait, None
        mine = self._turn.acquire(timeout=wait) if wait else self._turn.acquire(blocking=False)
        try:
            while mine and held is None:
                held = _try_lock(self.home / "act.lock")
                if held is None and time.monotonic() >= until:
                    break
                if held is None:
                    time.sleep(0.1)
            yield held is not None
        finally:
            if held is not None:
                held.close()
            if mine:
                self._turn.release()

    def _api(self, place=None) -> Api:
        """A record keeps its organization and project: other settings later must not make a running group look gone."""
        base = self.api
        if base is None:
            key = rulz_salad.known(home=self.home)["SALAD_API_KEY"][0]
            account = [key, *place] if key and place else rulz_salad.settings(home=self.home)
            base = Api(*account, sleep=self.sleep, wall=self.now)
        place = tuple(place or base.place)
        if place == base.place and base is self.api:
            return base
        return self._apis.setdefault((base.key, place), base.at(place))

    def api_of(self, rid) -> Api:
        """The Api for the project that a rental is in, or the one in the settings. SaladError without a key."""
        return self._api((self._record(SALAD.parse(rid)) or {}).get("place"))

    @staticmethod
    def intents() -> list:
        """Orders whose answer is not known yet: a rental says that itself here."""
        return []

    # -------- the order

    def _quota(self, api: Api) -> tuple[float | None, float | None]:
        """(how many machines the organization may have, how many it has). SaladError when the project cannot be read: its list
        is what later says that a group is gone."""
        quota = dict_of(api.get(f"{api.org}/quotas").get("container_groups_quotas"))
        api.list()
        return num(quota.get("container_replicas_quota")), num(quota.get("container_replicas_used"))

    def check(self) -> dict:
        """Whether the key, the organization and the project are right: {"most", "used"} machines of the organization."""
        try:
            most, used = self._quota(self._api())
        except SaladError as e:
            raise MarketError(str(e), "network") from None
        return {"most": most, "used": used}

    def gpus(self) -> list[dict]:
        """The GPUs to choose from, as SaladCloud lists them now."""
        try:
            classes = self._api().gpu_classes()
        except SaladError as e:
            raise MarketError(str(e), "network") from None
        out = []
        for gpu in filter(trains, classes):
            vram = re.search(r"\((\d+) ?GB\)", str(gpu["name"]))
            prices = {
                p: price_of({"priority": p, "container": {"resources": {"gpu_classes": [gpu.get("id")]}}}, [gpu])[1]
                for p in PRIORITIES
            }
            out.append(
                {
                    "id": gpu.get("id"),
                    "name": str(gpu["name"]),
                    "vram_gb": int(vram[1]) if vram else None,
                    "type": gpu["gpu_class_type"] if isinstance(gpu.get("gpu_class_type"), str) else "",
                    "high_demand": gpu.get("is_high_demand") is True,
                    "prices": {p: price for p, price in prices.items() if price is not None},
                    "limits": limits([gpu]),
                }
            )
        return out

    def free(self, order: dict) -> dict:
        """{priority: how many machines are online for this order}. None at one priority does not mean that none will come."""
        try:
            api = self._api()
            spec = clean_spec(order, api.gpu_classes())
        except SaladError as e:
            raise MarketError(str(e), "network") from None
        wanted = {
            "gpu_classes": spec["gpus"],
            "cpu": spec["cpu"],
            "memory": spec["ram_gb"] * 1024,
            "storage_amount": spec["disk_gb"] * GB,
        }
        return api.free({**wanted, "country_codes": spec["countries"]} if spec["countries"] else wanted)

    def rent(self, order: dict, send_id: str | None = None, note: str = "") -> dict:
        """Order a machine: from a click that showed `price` (dollars per hour) and the limit `dollars`. The group is created
        now, which costs nothing; tick() starts it when its image is prepared, for that price at most. Returns the
        record. MarketError `definite`: nothing was ordered."""
        key = self.public_key()
        try:
            api = self._api()
            classes = api.gpu_classes()
            spec = clean_spec(order, classes)
            now_price = current_price(spec, classes)
            most, used = self._quota(api)
        except SaladError as e:
            raise MarketError(f"Nothing was ordered: {e}", "network", True) from None
        price, dollars = num(order.get("price")), num(order.get("dollars"))
        window = num(order.get("window_hours", WINDOW_HOURS))
        moves = _whole(order, "moves", 0, 0, MOST_MOVES, "number of times that the run may go on on another machine")
        if price is None or price <= 0:
            _refuse("The price shown is not valid.")
        if now_price > price + 1e-9:
            _refuse(
                f"The price is ${now_price:.3f} per hour now, not ${price:.3f}: nothing was ordered.",
                "price",
                new_price=now_price,
            )
        if dollars is None or not price * LEAST / 3600 <= dollars <= 1000:
            _refuse(f"The spending limit must pay for at least {LEAST // 60} minutes (${price * LEAST / 3600:.2f}).")
        if window is None or not 0.5 <= window <= 72:
            _refuse("The time that the machine may go on without this PC must be from 0.5 to 72 hours.")
        if most is not None and used is not None and used >= most:
            _refuse(
                f"SaladCloud allows this organization {int(most)} machines, and all are taken. Stopped groups count too: remove "
                f"one, or ask for more in {PORTAL}.",
                "quota",
            )
        name, t = f"rulz-trainer-{uuid.uuid4().hex[:8]}", api.time()
        rec = {
            **self._blank(f"{SALAD.PREFIX}{name}", api, t),
            "ours": True,
            "send": send_id,
            "note": str(note)[:200],
            "spec": spec,
            "image": self.image,
            "gpu": self._gpu_name(spec["gpus"], classes),
            "price": price,
            "rate": price,
            "limit": dollars,
            "window": window * 3600,
            "moves_max": moves,
        }
        self._add(rec)
        try:
            api.change("POST", api.groups, group_body(name, spec, self.image, key))
        except MarketError as e:
            if e.definite:
                with self.lock:
                    data = self._load()
                    data["rentals"] = [r for r in data["rentals"] if r["id"] != rec["id"]]
                    _save_json(self.path, data)
                raise MarketError(f"Nothing was ordered: {e.message}", e.kind, True, e.status) from None
        self._act_now(rec["id"])
        with contextlib.suppress(OSError, MarketError):  # (it is ordered: an error now would say that it is not)
            rec = self._record(rec["id"])
        if rec["want"] != "run":
            raise MarketError(rec["message"], "refused", True)
        return rec

    @staticmethod
    def _gpu_name(gpus: list, classes: list[dict]) -> str:
        return " or ".join(str(g.get("name")) for g in classes if g.get("id") in gpus)

    @staticmethod
    def _blank(rid: str, api: Api, t: float) -> dict:
        return {
            "id": rid,
            "label": SALAD.name(rid),
            "place": list(api.place),
            "ours": False,
            "send": None,
            "note": "",
            "want": "run",
            "state": "asked",
            "spec": None,
            "image": "",
            "gpu": "",
            "price": None,
            "rate": 0.0,
            "limit": None,
            "window": 0.0,
            "created": t,
            "start_by": t + START_WITHIN,
            "starts": 0,
            "sent": None,
            "shown": False,
            "end": None,  # SaladCloud's planned end, read back
            "end_sent": None,  # the last one that was sent: it may be there without an answer
            "held": "",  # what SaladCloud's planned end was last set on: the started "group", its running "machine"
            "ahead": None,
            "machine": None,
            "since": None,
            "moves": 0,  # how often SaladCloud took the machine away, and how often that may be
            "moves_max": 0,
            "turn": 1,  # which machine with an empty disk this is
            "left": None,  # the id of the last one that was taken away, and when that was
            "moved_at": None,
            "asked_at": None,  # since when the next one has a node, or when another node was asked for
            "seen": None,
            "on": False,
            "busy": False,
            "ran": 0.0,
            "spent": 0.0,
            "priced": t,
            "near": False,
            "count": None,
            "stop_asked": None,
            "stop_taken": False,
            "stop_took": 0.0,  # when it was taken first
            "stopped_at": None,
            "blind_since": None,
            "message": "",
            "alerts": {},
        }

    # -------- clicks

    def _known(self, rid, project: str | None = None) -> dict:
        """The record of a group, which it gets now when somebody made the group by hand. Such a group can have the name of one
        in another project: `project` is the mark of the one that is meant. Without it a rental of this app means itself, and
        any other group is the one of the project in the settings."""
        rid = SALAD.parse(rid)
        name, rec, group = SALAD.name(rid), self._record(rid), None
        if rec is None or (mark(rec["place"]) != project if project else not rec["ours"]):
            try:
                api = self._api()
                if project and mark(api.place) != project:
                    _refuse(
                        f"{name} is in another project than the one in Settings. Look at the machines again, or stop it in {PORTAL}.",
                        "refused",
                    )
                if rec is None or tuple(rec["place"]) != api.place:
                    group = api.group(name)
            except rulz_salad.Unknown:
                if rec is None or project:
                    raise MarketError(f"SaladCloud has no group {name} (any more).", "gone", True) from None
            except SaladError as e:
                raise MarketError(str(e), "network") from None
            if rec and group is not None:
                if self._needed(rec):
                    _refuse(TWO.format(name=name), "refused")
                rec = None
        if rec is None:
            rec = {
                **self._blank(rid, api, api.time()),
                "want": "stop",
                "state": "running",
                "starts": 1,
                "image": str(dict_of(group.get("container")).get("image")),
            }
            self._add(rec)
        elif rec["state"] == "gone":  # (or only left alone: forget)
            try:
                self._api(rec["place"]).group(rec["label"])
            except rulz_salad.Unknown:
                raise MarketError(f"{rec['label']} does not exist any more.", "gone", True) from None
            except SaladError as e:
                raise MarketError(str(e), "network") from None
        return rec

    def stop(self, rid, project: str | None = None) -> dict:
        """Stop a group. Its disk goes with that. Returns after the first try: tick() asks again until SaladCloud shows no
        machine. `project`: as instances() says it, for a group that was chosen there. `taken` in the answer: whether SaladCloud
        took it, None when nothing had to be sent."""
        return self._end_it(rid, "stop", project)

    def destroy(self, rid, project: str | None = None) -> dict:
        """Stop a group and, once no machine is left, remove it: it holds nothing, but counts toward the account's quota."""
        return self._end_it(rid, "gone", project)

    def _end_it(self, rid, want: str, project: str | None) -> dict:
        rec = {"id": SALAD.parse(rid)}
        try:
            rec = self._known(rid, project)
            self._want(rec, want)
        except (OSError, MarketError) as e:
            kind = getattr(e, "kind", "state")
            if kind not in ("state", "lost"):
                raise
            known, sent, name = "want" in rec and kind == "state", False, SALAD.name(rec["id"])
            if "place" not in rec:  # (the record as it was read last, or the project in the settings)
                rec = dict(self._read_last(rec["id"], project) or rec)
            with contextlib.suppress(SaladError):
                if "place" not in rec and project in (None, mark(self._api().place)):
                    rec["place"] = list(self._api().place)
            if kind == "state" and ("place" in rec or project):
                click = rec if "place" in rec else {**rec, "project": project}
                self._wanted.add(self._click(click, want))
                for note in self._notes(click, want):
                    with contextlib.suppress(OSError):
                        note.touch()
            if "place" in rec:  # (else nobody knows which project is meant)
                with contextlib.suppress(SaladError):
                    sent = self._send_stop(self._api(rec["place"]), rec, zero=True)
            if sent:
                text = f"SaladCloud took the stop, but it could not be saved on this PC ({e}). Check in {PORTAL} that {name} "
                text += "is stopped" + (", or leave the app open until it is." if known else ".")
            else:
                text = f"The stop could not be sent, and not be saved on this PC either ({e}). Stop {name} in {PORTAL} now."
                text += " The app also keeps trying while it is open." if known else ""
            raise MarketError(text, "state") from None
        asked = (rec["id"], tuple(rec["place"]))
        self._sent.pop(asked, None)
        self._act_now(rec["id"])
        return {"id": rec["id"], "ok": True, "requested_at": self.now(), "taken": self._sent.get(asked)}

    def _read_last(self, rid: str, project: str | None) -> dict | None:
        """The record as it was read last. Without a project: only a rental of this app, as in _known."""
        rows = (r for r in self._last if r["id"] == rid)
        return next((r for r in rows if (mark(r["place"]) == project if project else r["ours"])), None)

    def foreign(self, rid, project: str) -> bool:
        """Whether SaladCloud shows a group without this app's image, and no record says that the app made it: for a stop while
        the records cannot be read. False when nobody can tell."""
        rid = SALAD.parse(rid)
        if self._read_last(rid, project):
            return False
        try:
            api = self._api()
            image = str(dict_of(api.group(SALAD.name(rid)).get("container")).get("image"))
            return mark(api.place) == project and OWN_IMAGE not in image
        except SaladError:
            return False

    def _want(self, rec: dict, want: str) -> None:
        """Put a click on record: stop, or stop and remove."""
        again = {"state": "stopping", "stopped_at": None, "count": None, "stop_taken": False, "stop_asked": None}
        self._put(rec, want=want, message="", **({} if rec["state"] == "stopping" else again))
        for done in WANTS[1 : WANTS.index(want) + 1]:
            self._wanted.discard(self._click(rec, done))
            for note in self._notes(rec, done):
                with contextlib.suppress(OSError):
                    note.unlink()

    def forget(self, rid) -> None:
        """Leave a rental alone that this app cannot see any more, such as one of a project without access. The user has to
        make sure in the Portal that it is stopped."""
        rec = self._record(SALAD.parse(rid))
        if rec and rec["state"] not in ENDED and "unseen" not in rec["alerts"]:
            _refuse(f"{rec['label']} can still be reached from here: stop it instead.", "refused")
        if rec:
            self._put(
                rec,
                want="stop",
                state="gone",
                on=False,
                alerts={},
                message=f"Left alone. Check in {PORTAL} that it is stopped.",
            )

    def start(self, rid) -> dict:
        SALAD.parse(rid)
        raise MarketError(
            "A stopped SaladCloud machine starts again with an empty disk. Send the run again instead.", "refused", True
        )

    def set_limit(self, rid, dollars) -> dict:
        """Another spending limit for a rental that goes on."""
        rec, dollars = self._record(SALAD.parse(rid)), num(dollars)
        if rec is None or not rec["ours"]:
            _refuse("This app did not order this machine, so it has no spending limit here.", "refused")
        if rec["want"] != "run":
            _refuse("This machine is already being stopped.", "refused")
        if dollars is None or not rec["spent"] < dollars <= 1000:
            _refuse(f"The spending limit must be more than the ${rec['spent']:.2f} spent so far.")
        self._put(rec, limit=dollars, near=False)
        self._act_now(rec["id"])
        return self._record(rec["id"])

    # -------- the loop

    def tick(self) -> list[dict]:
        """One look at every rental that needs one, and its next step. Returns what happened since the last call, for notes
        to the user: [{"id", "send", "event", "text"}]. What is true is in the records, not in these."""
        with self.acting() as mine:
            for rec in self._load()["rentals"] if mine else []:
                try:
                    if self._due(rec):
                        self._tried[rec["id"]] = self.now()
                        self._advance(rec["id"])
                    self._troubled.pop(rec["id"], None)
                except Exception as e:  # noqa: BLE001  (one rental's trouble must not keep the others from being ended)
                    self._trouble(rec, e)
        events, self._events = self._events, []
        return events

    def _trouble(self, rec: dict, e: Exception) -> None:
        rid, kind = str(rec.get("id")), type(e).__name__
        if self._troubled.get(rid) != kind:
            log.error("the step for %s failed", rid, exc_info=e)
            self._events.append(
                {
                    "id": rid,
                    "send": rec.get("send"),
                    "event": "trouble",
                    "text": f"This app cannot look after {rid} ({kind}: {str(e)[:200]}). Check it in {PORTAL}.",
                }
            )
        self._troubled[rid] = kind

    def _act_now(self, rid: str) -> None:
        """The first step right after a click. What fails here is not the click's failure: it is on record, and tick() goes on."""
        with self.acting(wait=5) as mine:
            if mine:
                with contextlib.suppress(Exception):
                    self._advance(rid)
                return
        rec = self._record(rid)  # another window is in the middle of something: a stop does not wait for that
        if rec["want"] != "run" and rec["starts"]:
            with contextlib.suppress(SaladError):
                self._send_stop(self._api(rec["place"]), rec)

    def _rests(self, rec: dict) -> bool:
        return rec["state"] == "stopped" and rec["want"] != "gone" and not self._noted(rec)

    def _needed(self, rec: dict) -> bool:
        """Whether a rental still needs this app: until its machine is gone, its group is removed when that was asked for, and one
        last look came later than SETTLE, however long the app was closed in between. A click that is not saved yet needs it too,
        also for one that was left alone."""
        if rec["state"] == "gone":
            return bool(self._noted(rec))
        return not self._rests(rec) or (rec["seen"] or 0) < rec["stopped_at"] + SETTLE

    def needed(self) -> bool:
        return any(self._needed(r) for r in self.rentals())

    def _due(self, rec: dict) -> bool:
        return self._needed(rec) and (not self._rests(rec) or abs(self.now() - self._tried.get(rec["id"], 0)) >= 60)

    def _advance(self, rid: str) -> None:
        rec = self._record(rid)
        try:
            api = self._api(rec["place"])
        except SaladError as e:  # (the settings have no key any more)
            self._seen_again(rec, Look("refused", why=str(e)), self.now())
            return
        look = self._look(api, rec)
        try:
            click = self._noted(rec)
            if click:
                self._want(rec, click)
            self._count(api, rec, look)
            if rec["want"] == "run":
                self._run(api, rec, look, api.time())
            if rec["want"] != "run":
                self._finish(api, rec, look, api.time())
        except (OSError, MarketError) as e:  # the record cannot be saved: end it without
            if getattr(e, "kind", "") == "lost" and (not rec["starts"] or rec["state"] in ENDED):
                return  # (its order was refused at this moment, or it had ended: nothing is left to look after)
            if rec["starts"] and rec["state"] not in ENDED and (rec["want"] != "run" or self._left(rec) <= 0):
                self._send_stop(api, rec, zero=True)
            raise

    def _look(self, api: Api, rec: dict) -> Look:
        name = SALAD.name(rec["id"])
        try:
            try:
                group = api.group(name)
                rows = api.instances(name)
            except rulz_salad.Unknown:
                if any(g.get("name") == name for g in api.list()):
                    return Look("blind", why="SaladCloud's answers do not agree.")
                return Look("missing")
            if not dict_of(group.get("current_state")).get("status"):
                return Look("blind", why="SaladCloud gave an answer that this app cannot read.")
            return Look("seen", group, rows)
        except rulz_salad.Refused as e:
            return Look("refused", why=str(e))
        except SaladError as e:
            return Look("blind", why=str(e))

    def _count(self, api: Api, rec: dict, look: Look) -> None:
        """What it cost up to now. Time between two looks counts in full when either showed the machine running, and a long
        gap also when a machine was on its way at its start. So this is rather too much than too little. (SaladCloud's API
        does not give the real sum.)"""
        if look.kind in ("blind", "refused"):
            return
        t = self.answered[rec["id"]] = api.time()
        took = max(0.0, t - rec["seen"]) if rec["seen"] else 0.0
        # After a long gap nobody knows what became of a start: it is not sent again.
        shown = rec["shown"] or rec["state"] == "starting" and t - max(rec["seen"] or 0, rec["sent"]) > 60
        # When it ended in between, the stop that SaladCloud took did it, or its plan (0 machines are left; one that it started
        # late runs for an hour at most). Without a sign of either, all of the time counts.
        if not look.running:
            seen, plan, until = rec["seen"] or t, max(rec["end"] or 0, rec["end_sent"] or 0), t
            useless = rec["on"] and seen > rec["stop_took"] + 60  # (it ran on after that stop)
            if rec["stop_taken"] and look.status in STOPPED and not useless:
                until = max(seen, rec["stop_took"])
            elif plan and look.group.get("replicas") == 0:
                until = plan if rec["on"] else max(plan, seen + 3600)
            took = min(took, max(0.0, until + 120 - seen))
        most = max(1, rec["on"], len(look.running))  # (two can run at once, and nobody knows since when or until when)
        coming = ("starting", "leaving", "moving", "stopping")
        between = took > 60 and (rec["busy"] or rec["starts"] and rec["state"] in coming)
        took = took if rec["on"] or look.running or between else 0.0
        self._put(
            rec,
            seen=t,
            ahead=api.ahead,
            shown=shown,
            on=len(look.running),
            busy=bool(look.rows),
            ran=rec["ran"] + took,
            spent=rec["spent"] + took * rec["rate"] / 3600 * most,
        )

    @staticmethod
    def _left(rec: dict) -> float:
        """Seconds of running that the limit still pays for, at the last look that showed something. (`on`: how many machines ran
        then. The one before can still be there beside its replacement, and both are billed.)"""
        return (rec["limit"] - rec["spent"]) / rec["rate"] / max(1, rec["on"]) * 3600

    def _lasting(self, rec: dict, what: str, t: float, need: tuple[int, int]) -> bool:
        """Whether `what` was seen in enough looks in a row, over enough seconds. One odd answer proves nothing."""
        count = rec["count"] or {}
        if count.get("what") != what:
            count = {"what": what, "first": t, "looks": 0}
        count = {**count, "looks": count["looks"] + 1}
        self._put(rec, count=count)
        return count["looks"] >= need[0] and t - count["first"] >= need[1]

    def _planned(self, rec: dict) -> str:
        return (
            self._at_limit(rec)
            if self._left(rec) < 300
            else "SaladCloud ended the machine at its planned time, because this app was not running or offline."
        )

    @staticmethod
    def _at_limit(rec: dict) -> str:
        return f"The spending limit of ${rec['limit']:.2f} was reached."

    def _over(self, rec: dict, message: str, asked: float | None = None) -> None:
        """It is not wanted any more. The caller goes on with _finish. asked: since when it is being stopped."""
        self._put(
            rec,
            want="stop",
            state="stopping",
            message=rec["message"] or message,
            count=None,
            stop_taken=False,
            stop_asked=asked,
        )

    @staticmethod
    def _sure_end(rec: dict) -> bool:
        """Whether SaladCloud's planned end was confirmed on the running machine. Only that was seen to work."""
        return bool(rec["end"] and rec.get("held") == "machine" and "end" not in rec["alerts"])

    def _seen_again(self, rec: dict, look: Look, t: float) -> bool:
        """False without a usable answer, which after a while is an alert: nobody watches the machine then."""
        if look.kind in ("seen", "missing"):
            self._put(rec, blind_since=None)
            self._alert(rec, "unseen")
            return True
        since = rec["blind_since"] or t
        self._put(rec, blind_since=since)
        if t - since >= UNSEEN or look.kind == "refused":
            plan = ""
            if rec["starts"]:
                plan = (
                    f" SaladCloud itself ends the machine at {clock(rec['end'])}."
                    if self._sure_end(rec)
                    else f" It may go on billing, and an end by SaladCloud itself is not confirmed: look in {PORTAL} now."
                )
            if self._alert(rec, "unseen", f"{rec['label']} cannot be watched or stopped from here: {look.why}{plan}"):
                self._event(rec, "unseen", rec["alerts"]["unseen"])
        return False

    # -------- wanted

    def _run(self, api: Api, rec: dict, look: Look, t: float) -> None:
        if not self._seen_again(rec, look, t):  # (SaladCloud's planned end keeps the limit then)
            return
        state = rec["state"]
        if look.kind == "missing":
            if state == "asked":
                if t > rec["created"] + ASK_WAIT:
                    self._over(rec, "SaladCloud did not take the order. Nothing was billed: send the run again.")
            elif self._lasting(rec, "missing", t, MISSING):
                self._over(rec, "The group was deleted outside the app.")
            return
        if state == "asked":
            wrong = differs(look.group, rec)
            if wrong:
                if (
                    look.group.get("autostart_policy") is not False
                ):  # (it may start by itself: then a stop has to be proven)
                    self._put(rec, starts=1)
                return self._over(
                    rec,
                    f"SaladCloud made something else than was ordered ({wrong}). It was not started, and nothing was "
                    "billed.",
                )
            self._put(rec, state="preparing")
        if rec["state"] == "preparing":
            if look.rows:
                self._put(rec, starts=1)
                return self._over(rec, "The group was started outside the app, so it is stopped.")
            if look.status == "failed":
                return self._over(rec, f"SaladCloud could not prepare the image {rec['image']}. Nothing was billed.")
            if look.status == "stopped" or t > rec["start_by"]:
                self._start(api, rec, look, t)
        elif rec["state"] == "starting":
            self._starting(api, rec, look, t)
        elif rec["state"] == "leaving":
            if self._no_machine(api, rec, look, t):
                self._start(api, rec, look, t)
            elif t > rec["stop_asked"] + STOP_LIMIT:
                self._over(rec, "A machine that did not get ready in time could not be stopped.", rec["stop_asked"])
        elif rec["state"] == "running":
            self._running(api, rec, look, t)
        elif rec["state"] == "moving":
            self._moving(api, rec, look, t)

    def _start(self, api: Api, rec: dict, look: Look, t: float) -> None:
        """Every start goes through here. What does not work now is tried again at the next look, until start_by."""
        if t > rec["start_by"]:
            return self._over(
                rec,
                rec["alerts"].get("start")
                or "The machine could not be started in time after your click. Nothing "
                "more is started: send the run again.",
            )
        if rec["starts"] >= STARTS:
            return self._over(
                rec,
                f"{STARTS} machines in a row did not get ready. Nothing was billed for them: try again later, or "
                "choose another GPU.",
            )
        if look.status not in STOPPED:  # (set to 0 machines only: back to 1 would start one at once)
            return self._send_stop(api, rec)
        try:
            price = current_price(rec["spec"], api.gpu_classes())
        except SaladError as e:
            self._alert(rec, "start", f"The machine is not started yet: {e}")
            return
        if price > rec["price"] + 1e-9:
            return self._over(
                rec, f"The price is ${price:.3f} per hour now, not ${rec['price']:.3f}: no machine is started."
            )
        self._put(rec, rate=price, priced=t)
        left = self._left(rec)
        if left < LEAST:
            return self._over(rec, f"The spending limit of ${rec['limit']:.2f} does not pay for another start.")
        if api.ahead is None or not self._set_end(api, rec, t + min(rec["window"], left), look.group.get("replicas")):
            self._alert(
                rec,
                "start",
                "The machine is not started yet: SaladCloud did not take the time at which it has to end it by itself.",
            )
            return
        try:
            again = current_price(rec["spec"], api.gpu_classes())
        except SaladError:
            return
        now = api.time()
        # (slow answers, or a PC that slept, or a click that could not be saved: all of this is checked again)
        if again != price or now > t + 120 or self._noted(rec):
            return
        self._put(
            rec,
            state="starting",
            starts=rec["starts"] + 1,
            sent=now,
            held="",
            shown=False,
            count=None,
            machine=None,
            stop_taken=False,
        )
        if rec["want"] != "run" or api.time() > now + 60:  # (a click since the look, or a PC that slept)
            return
        try:
            api.change("POST", f"{api.groups}/{SALAD.name(rec['id'])}/start")
        except MarketError as e:
            if e.definite and e.status != 429:
                return self._over(rec, f"SaladCloud refused to start the machine. {e.message}")
            return  # (not known, or too many calls: the next looks show it)
        self._alert(rec, "start")
        self._event(rec, "started", f"{rec['gpu']} is on its way. It is billed from the moment it runs.")

    def _starting(self, api: Api, rec: dict, look: Look, t: float) -> None:
        if look.running:
            self._alert(rec, "start")
            return self._runs(api, rec, look, t, look.running[0])
        if look.off and look.group.get("replicas") == 0:
            return self._over(rec, self._planned(rec))
        if look.off and rec["shown"]:
            if t > rec["sent"] + START_SEEN and self._lasting(rec, "off", t, EMPTY):
                self._over(rec, "The group was stopped outside the app.")
        elif look.off:
            if t > rec["sent"] + START_SEEN:
                self._start(api, rec, look, t)
        else:
            self._put(rec, shown=True, count=None)
            if t > rec["sent"] + NODE_WAIT:
                self._put(rec, state="leaving", stop_asked=t, stop_taken=False, count=None)
                self._no_machine(api, rec, look, t)
            else:
                self._hold(api, rec, look, t)

    def _runs(self, api: Api, rec: dict, look: Look, t: float, row: dict, **more) -> None:
        machine = {"id": str(row.get("id")), "machine": str(row.get("machine_id"))}
        self._put(rec, state="running", machine=machine, since=t, count=None, **more)
        self._event(rec, "running", f"{rec['gpu']} runs, for ${rec['rate']:.3f} per hour.")
        self._hold(api, rec, look, t)

    def _running(self, api: Api, rec: dict, look: Look, t: float) -> None:
        if rec["machine"].get("emptied"):
            return self._moved(api, rec, look, t, None)
        ids = [str(r.get("id")) for r in look.rows]
        here = rec["machine"]["id"] in ids  # (the old one may still be listed beside its replacement)
        others = [i for i in ids if not here or i not in (rec["machine"]["id"], rec.get("left"))]
        # (one answer proves nothing: ending a run by mistake loses its work)
        if (others or not look.rows and not look.off) and self._lasting(rec, "moved", t, EMPTY):
            return self._moved(api, rec, look, t, rec["machine"]["id"])
        if look.off:
            if look.group.get("replicas") == 0:
                self._over(rec, self._planned(rec))
            elif self._lasting(rec, "off", t, EMPTY):
                self._over(rec, "The group was stopped outside the app.")
            return
        if look.rows and not others:
            self._two(rec, look, t)
        self._hold(api, rec, look, t)

    def _two(self, rec: dict, look: Look, t: float) -> None:
        """The machine before this one is still there. SaladCloud ends it by itself, and only that can end it alone."""
        if len(look.running) < 2:
            self._put(rec, count=None)
            self._alert(rec, "two")
        elif self._lasting(rec, "two", t, AT_ONCE):
            text = f"SaladCloud shows {len(look.running)} machines of {rec['label']} running at once, although the group is set to one. "
            text += f"All of them are billed, and count toward the spending limit of ${rec['limit']:.2f}. Only one has the run: when "
            text += f"that does not end by itself, stop the machine here, or look in {PORTAL}."
            if self._alert(rec, "two", text):
                self._event(rec, "two", text)

    def emptied(self, rid, machine: str) -> None:
        """The machine with this id has another disk than before, an empty one (seen over ssh: SaladCloud's list does not tell).
        The next look takes that for a move."""
        rec = self._record(SALAD.parse(rid))
        if rec and rec["state"] == "running" and rec["machine"]["id"] == machine and not rec["machine"].get("emptied"):
            self._put(rec, machine={**rec["machine"], "emptied": True})

    def _moved(self, api: Api, rec: dict, look: Look, t: float, left: str | None) -> None:
        """The machine was taken away, and what was on its disk with it. SaladCloud looks for another one by itself. `left`: the
        id of the old one, None when it goes on with a new disk."""
        before, most = rec.get("moves") or 0, rec.get("moves_max") or 0
        if before >= most:
            self._put(rec, moves=before + 1)
            text = "SaladCloud's machine was taken away, and another one begins with an empty disk. What was not downloaded is lost."
            if before:
                often = f"{before} time{'s' if before > 1 else ''}"
                text = f"SaladCloud's machine was taken away again, as {often} before. That is as often as was allowed at the order. "
                text += "What was not downloaded is lost."
            self._over(rec, text)
            return self._event(rec, "lost")
        self._alert(rec, "two")
        self._put(
            rec,
            state="moving",
            moves=before + 1,
            machine=None,
            since=None,
            left=left,
            moved_at=t,
            asked_at=t,
            held="",
            count=None,
        )
        text = f"SaladCloud took the machine of {rec['label']} away and looks for another one. {search_costs(rec)}"
        self._event(rec, "moved", text if left else f"The machine of {rec['label']} has a new, empty disk.")
        return self._moving(api, rec, look, t)

    def _moving(self, api: Api, rec: dict, look: Look, t: float) -> None:
        """Until SaladCloud's replacement runs. It has the same limit, and SaladCloud's planned end stands for it too."""
        new = next((r for r in look.running if str(r.get("id")) != rec["left"]), None)
        if new:
            return self._runs(api, rec, look, t, new, turn=(rec.get("turn") or 1) + 1)
        back = bool(look.running) and len(look.rows) == 1
        if back and self._lasting(rec, "back", t, EMPTY):  # (the old one, as it was: nothing is lost)
            return self._runs(api, rec, look, t, look.running[0], moves=max(0, rec["moves"] - 1))
        if look.off:
            if look.group.get("replicas") == 0:
                self._over(rec, self._planned(rec))
            elif self._lasting(rec, "off", t, EMPTY):
                self._over(rec, "The group was stopped outside the app.")
            return
        if not back:
            self._put(rec, count=None)
        if t > rec["moved_at"] + MOVE_WAIT:
            text = f"SaladCloud took the machine away and gave no other one within {MOVE_WAIT // 3600} hours. "
            return self._over(rec, text + "What was not downloaded is lost.")
        rows = [r for r in look.rows if str(r.get("id")) != rec["left"]] or look.rows  # (not the old one, beside its replacement)
        there = next((r for r in rows if r.get("state") not in ("allocating", "running")), None)
        if there is None:  # (no node yet: nothing to give back)
            self._put(rec, asked_at=t)
        elif t > rec["asked_at"] + NODE_WAIT:
            self._put(rec, asked_at=t)
            with contextlib.suppress(MarketError):
                api.change("POST", f"{api.groups}/{SALAD.name(rec['id'])}/instances/{there.get('id')}/reallocate")
        self._hold(api, rec, look, t)

    def _hold(self, api: Api, rec: dict, look: Look, t: float) -> None:
        """The limit, and SaladCloud's planned end ahead of the time that the limit still pays for."""
        if t > rec["priced"] + PRICE_EVERY:
            with contextlib.suppress(SaladError):
                price, old = current_price(rec["spec"], api.gpu_classes()), rec["rate"]
                self._put(rec, rate=price, priced=t)
                if price > old + 1e-9:
                    self._event(
                        rec,
                        "price",
                        f"{rec['label']} costs ${price:.3f} per hour now, not ${old:.3f}. The spending limit stays.",
                    )
        left = self._left(rec)
        if left <= 0:
            return self._over(rec, self._at_limit(rec))
        if left < NEAR and not rec["near"] and rec["state"] == "running":
            self._put(rec, near=True)
            self._event(
                rec,
                "limit_near",
                f"{rec['label']} reaches its spending limit of ${rec['limit']:.2f} in {max(1, round(left / 60))} "
                "minutes. It is stopped then, and what was not downloaded is lost.",
            )
        # Set again on the started group and on the running machine: only a change made while it runs was seen to work.
        end, stage = t + min(rec["window"], left), "machine" if rec["state"] == "running" else "group"
        new, there = rec["held"] != stage, has_end(look.group, rec["end"])
        if new and end // 60 * 60 == rec["end"]:
            end -= 60  # (another minute, so that reading it back proves this change)
        step = 120 if stage == "machine" and left <= rec["window"] else min(MOVE_EVERY, rec["window"] / 3)
        if new or not there or end > rec["end"] + step or end < rec["end"] - 60:
            if self._set_end(api, rec, end):
                self._put(rec, held=stage)
                self._alert(rec, "end")
            elif new or not there:
                if self._alert(
                    rec,
                    "end",
                    f"SaladCloud has not confirmed that it ends {rec['label']} by itself. Keep this PC on: "
                    "without it, the machine may go on billing.",
                ):
                    self._event(rec, "no_planned_end", rec["alerts"]["end"])
            elif end < rec["end"] - 60:  # (the limit is lower, the price is higher, or two machines run)
                if self._alert(
                    rec,
                    "end",
                    f"SaladCloud has not taken an earlier end for {rec['label']}: by itself it ends the machine at "
                    f"{clock(rec['end'])}, which is later than the spending limit pays for. Keep this PC on: this app ends the "
                    "machine in time.",
                ):
                    self._event(rec, "no_planned_end", rec["alerts"]["end"])
            elif rec["end"] < t + NEAR:
                self._alert(
                    rec,
                    "end",
                    f"SaladCloud does not take another end for {rec['label']}: it ends the machine at {clock(rec['end'])}.",
                )

    def _set_end(self, api: Api, rec: dict, at: float, replicas=1) -> bool:
        """Have SaladCloud set the group to 0 machines at the minute `at`, and read that back. Safe to repeat."""
        end, name = at // 60 * 60, SALAD.name(rec["id"])
        body = {"scheduled-scaling-enabled": True, "scaling-actions": planned(end)}
        self._put(rec, end_sent=end)
        for _ in range(2):
            with contextlib.suppress(MarketError):
                api.change("PATCH", f"{api.groups}/{name}", body if replicas == 1 else {**body, "replicas": 1})
            for _ in range(2):  # (a read right after a change may still show the old state)
                with contextlib.suppress(SaladError):
                    group = api.group(name)
                    if has_end(group, end) and group.get("replicas") == 1:
                        self._put(rec, end=end)
                        return True
                self.sleep(3)
        return False

    # -------- not wanted

    def _send_stop(self, api: Api, rec: dict, zero: bool = False) -> bool:
        """zero: set the group to 0 machines too, the other way to end it. Returns whether SaladCloud took one of them."""
        path, taken = f"{api.groups}/{SALAD.name(rec['id'])}", False
        for call in [("POST", f"{path}/stop")] + [("PATCH", path, {"replicas": 0})] * zero:
            try:
                api.change(*call)
            except MarketError:
                continue
            taken = True
            with contextlib.suppress(OSError, MarketError):
                self._put(rec, stop_taken=True, **({} if rec.get("stop_taken") else {"stop_took": api.time()}))
        self._sent[rec["id"], tuple(rec["place"])] = taken
        return taken

    def _no_machine(self, api: Api, rec: dict, look: Look, t: float) -> bool:
        """Whether the stop is done; else ask for it (again). SaladCloud answers a start before it shows, so one quiet look
        proves nothing, least of all when it has not taken a stop."""
        if look.off:
            if self._lasting(rec, "quiet", t, QUIET[rec["stop_taken"]]):
                return True
        else:
            self._put(rec, count=None)
        if not look.off or not rec["stop_taken"]:
            self._send_stop(api, rec, zero=t > (rec["stop_asked"] or t) + 60)
        return False

    def _finish(self, api: Api, rec: dict, look: Look, t: float) -> None:
        if (
            rec["state"] == "stopped"
            and not look.rows
            and (look.off or look.kind != "seen" or look.status == "pending")
        ):
            if rec["want"] == "gone":
                self._remove(api, rec, look, t)
            return
        if rec["state"] == "stopped" and t > max(rec["stopped_at"] + SETTLE, (rec["end"] or 0) + REPEAT):
            # (no late start of this app: SaladCloud's planned end would have ended that)
            return self._event(
                rec,
                "running_again",
                f"{rec['label']} runs again, although this app had stopped it. If you did not start it, stop it here or in "
                f"{PORTAL}."
                + (
                    " If you did: SaladCloud still has this app's plan and stops it at the next full hour, unless you "
                    "switch off its scheduled scaling there."
                    if t < next_hour(rec["end"] or 0) + HOURS * 3600
                    else ""
                ),
            )
        if rec["state"] == "stopped":  # it came back
            self._put(rec, state="stopping", stopped_at=None, count=None, stop_taken=False, stop_asked=t)
        if not rec["stop_asked"]:
            self._put(rec, stop_asked=t)
        seen = self._seen_again(rec, look, t)
        if look.kind == "missing" and (rec["starts"] == 0 or self._lasting(rec, "missing", t, MISSING)):
            return self._ended(rec, t, "gone" if rec["starts"] else "stopped")
        if seen and not rec["starts"] and not look.rows:  # (never started: there is nothing to stop)
            return self._ended(rec, t)
        if look.kind != "missing" and self._no_machine(api, rec, look, t):
            return self._ended(rec, t)
        if t > rec["stop_asked"] + STOP_LIMIT and self._alert(
            rec,
            "stop",
            f"{rec['label']} MAY STILL BE RUNNING AND BILLING: SaladCloud has not confirmed the stop. Stop it now in {PORTAL}. "
            "The app keeps trying."
            + (f" SaladCloud's own stop is planned for {clock(rec['end'])}." if self._sure_end(rec) else ""),
        ):
            self._event(rec, "stop_failed", rec["alerts"]["stop"])

    def _ended(self, rec: dict, t: float, state: str = "stopped") -> None:
        self._put(rec, state=state, stopped_at=t, on=False, count=None, alerts={}, message=rec["message"] or "Stopped.")
        self._event(rec, "ended")

    def _remove(self, api: Api, rec: dict, look: Look, t: float) -> None:
        if look.kind == "missing":
            self._put(rec, state="gone", count=None)
        elif look.kind == "seen":
            with contextlib.suppress(MarketError):  # (the next look shows it)
                api.change("DELETE", f"{api.groups}/{SALAD.name(rec['id'])}")

    # -------- what the pages show

    def instances(self) -> list[dict]:
        """Every group of the project in the settings and of the open rentals, in the shape of rulz_market.parse_instance.
        Raises MarketError when the project could not be read: a machine that is not listed must be gone. A rental in
        another project that cannot be read has no actual_status: nobody can tell."""
        records = {r["id"]: r for r in self.rentals()}
        try:
            here = self._api().place
            out = self._listed(here, records)
        except SaladError as e:
            raise MarketError(str(e), "network") from None
        for place in sorted({tuple(r["place"]) for r in records.values() if r["open"]} - {here}):
            try:
                shown = {row["id"] for row in out}
                out += [row for row in self._listed(place, records) if row["id"] not in shown]
            except (rulz_salad.Refused, rulz_salad.Unknown) as e:
                for rec in records.values():
                    if rec["open"] and tuple(rec["place"]) == place and rec["id"] not in {row["id"] for row in out}:
                        out.append(
                            _row(
                                rec["id"],
                                rec,
                                place,
                                actual_status="",
                                status="unknown",
                                status_msg=str(e),
                                gpu_name=rec["gpu"],
                                dph_total=rec["rate"],
                                image=rec["image"],
                            )
                        )
            except SaladError as e:
                raise MarketError(str(e), "network") from None
        return out

    def _listed(self, place, records: dict) -> list[dict]:
        api, out = self._api(place), []
        classes = api.gpu_classes()
        for group in api.list():
            name = str(group.get("name"))
            try:
                rows = api.instances(name)
            except rulz_salad.Unknown:  # removed since, or one odd answer
                if any(g.get("name") == name for g in api.list()):
                    raise SaladError("SaladCloud's answers do not agree.") from None
                continue
            rec = records.get(f"{SALAD.PREFIX}{name}")
            out.append(self._shown(group, rows, classes, rec if rec and tuple(rec["place"]) == tuple(place) else None, place))
        return out

    @staticmethod
    def _shown(group: dict, rows: list[dict], classes: list[dict], rec: dict | None, place) -> dict:
        look, (gpu, price) = Look("seen", group, rows), price_of(group, classes)
        price = price or (rec or {}).get("rate") or 0.0
        still = bool(rec and rec["open"])  # (on its way, or its stop is not proven yet: it does not rest)
        coming = still and rec["want"] == "run" or not look.off and look.status != "pending"
        row = (look.running or look.rows or [{}])[0]
        said = str(row.get("state") or look.status)
        if said == "downloading" and num(row.get("pulling_progress")) is not None:
            said += f" the image, {round(num(row['pulling_progress']))}%"
        actual = "running" if look.running else "exited" if look.off and not still else "loading"
        container = dict_of(group.get("container"))
        memory = [int(m) for m in re.findall(r"\((\d+) ?GB\)", gpu)]
        return _row(
            f"{SALAD.PREFIX}{group.get('name')}",
            rec,
            place,
            status=actual,
            actual_status=actual,
            intended_status="running" if coming else "stopped",
            status_msg=said,
            gpu_name=gpu,
            gpu_ram_mb=min(memory, default=0) * 1024,
            dph_total=price,
            disk_gb=(num(dict_of(container.get("resources")).get("storage_amount")) or 0) / GB,
            billing=bool(look.running),
            per_hour=price if look.running else 0.0,
            image=str(container.get("image") or ""),
            ssh_host=str(row.get("ssh_ip") or ""),
            ssh_port=row.get("ssh_port"),
        )


def _row(rid: str, rec: dict | None, place, **known) -> dict:
    """One group in the shape of rulz_market.parse_instance, with `ours`, and `project`: see mark()."""
    rec = rec or {}
    row = {"id": SALAD.parse(rid), "label": SALAD.name(rid), "status": "", "actual_status": "", "status_msg": ""}
    row.update(
        intended_status="running" if rec.get("want") == "run" else "stopped", gpu_name="", num_gpus=1, gpu_ram_mb=0
    )
    row.update(dph_total=0.0, storage_per_hour=0.0, disk_gb=0.0, billing=bool(rec.get("on")), per_hour=0.0, image="")
    row.update(started=rec.get("since"), geolocation="", min_bid=None, ssh_host="", ssh_port=None, public_ip="")
    row.update(machine_id=None, host_id=None, ours=bool(rec.get("ours")), project=mark(place))
    row.update(known)
    return {**row, "is_rulz": row["ours"] or OWN_IMAGE in row["image"]}
