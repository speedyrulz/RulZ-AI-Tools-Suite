"""`train` on a rented vast.ai machine (docs/workflow-steps.md in the suite repository, "On a rented machine"; the rules
are docs/job-contract.md's "Long jobs" and "Rentals").

The settings, the checks and the result are jobs_train's; the machine is jobs_rent's. One start key is one rent and one
send of the app (rulz_send.rent_and_send): a command that finds its key follows that send, whoever runs it, and never
rents under it again. What a key's job.json says decides how a command that comes later goes on:

| job.json | The rental in it | Then |
| --- | --- | --- |
| open | none | Killed before the rent was recorded, so it was not sent: called off, and a new job |
| open | any | The send of the key is followed to its end |
| ended | held | First what became of the machine since (the runner's rental-end), without `held`. Then, by the run: |
| | the run had finished | Its saves again, then done; a machine that still runs stays held |
| | a Stop cut it short | No result. A machine that still runs is stopped first; then a new job, as in the last line |
| ended | settled, but the user started the machine again | The job goes on: its files come here, then the machine is ended as approved |
| ended | settled, and the run had finished | Its saves again, then done. Files that are not here: files-missing |
| ended | settled, and the run failed or was stopped | A new job with a new key, from the newest state on this PC |

The training ends when the approved hours are over (Rentals.seconds_left), half an hour before the machine's own timer:
time for its last save and the downloads.

A machine that is far too slow while it gets the model (Download), or whose start took too long, is given up: it made
nothing, so it is ended as `delete` and another one is rented within what is left of the approved money (give_up)."""
from __future__ import annotations

import math
import re
import time
from pathlib import Path

from . import jobs_common as jc
from . import jobs_rent as jr
from . import jobs_train as jt
from . import rulz_job as rj

RUNS = "rented.json"  # in .work: {"runs": [{"key", "folder", "from"}]}, the runs of this step's rentals, oldest first
CONFIG = "config.yaml"  # in .work: the settings with this PC's paths, as the test on either place needs them
FILES = "files.json"  # in .work: {"key", "files": {name: size}}, what the run had made on the machine when it was over
STATE = "state.json"  # in .work: {"key", "step", "early"}, the newest training state on the machine when the run was over (None: none)
SETTLED_STATE = 15.0  # seconds after the end of a run until its machine lists its last state (it leaves out what is younger than 10)
HOURS = "hours.json"  # in .work: {"key"}, the approved hours ended this key's training
LOOK = 60.0  # seconds between two searches for an offer
STOP_AGAIN = 120.0  # seconds between two Stops sent to a run
SAVE_WAIT = 480.0  # seconds a training gets after a Stop to save and end
FETCH_WAIT = 420.0  # and then its files to arrive
END_WAIT = 540.0  # and then the machine to stop: together under the runner's half hour
AFTER_WAIT = 5400.0  # seconds an ending the approval asked for may take: the proof alone may take 40 minutes
PULL_TRIES = 3
GOING = ("already going", "being moved")  # in what the Fleet answers when a download has to wait for another one or a move
CALL_OFF = 1200.0  # seconds calling off a rent may take: the app itself looks for the machine for ten minutes
CLOSE_WAIT = 300.0  # seconds the app may take to close its send of a rent that was not sent
UNREAD_WAIT = 600.0  # seconds its record of the sends may be unreadable before a training is given up
REST_WAIT = 1800.0  # seconds a machine may be at rest with nobody moving its send on
ANSWER_WAIT = 300.0  # seconds a machine the user started again gets to say what became of its run
SLOW = 10.0  # seconds the first question to vast.ai may take in `check` before the second is left out
SETUP_GB = 5.0  # what the machine downloads to install the Trainer itself
FAST = 0.02  # GB a second: 84 of the 85 model files that were measured on rented machines came faster
SETTLE = 600.0  # seconds a machine gets for its downloads beside the time they take at FAST
WINDOW = 300.0  # seconds the rate is taken over: a good machine stood still for two and a half minutes
NEARLY = 300.0  # a file that is through in so many seconds is waited for
BIG = 1.0  # GB: only the rate of a file of that size counts (small ones come from other servers)
GAP = 120.0  # seconds between two looks, at most, for the time between them to count
KILL_AGAIN = 60.0  # seconds between two kills sent to the run of a machine that is given up
REPLACE = 2  # machines that one command rents in the place of slow ones
LATES = 2  # machines in a row that were not ready in time: then the fault is hardly theirs
DOWNLOADING = "Downloading"  # how the run's stage begins while it gets a file
LATE = {"boot": "did not start within 25 minutes", "setup": "was not ready within 45 minutes"}  # by the send's `late`
FETCHES, WORKS, OVER = "fetches", "works", "over"  # what a machine says of its run (Rented.doing)
SLOW_START = "was too slow with the download of the model"  # (measured by an earlier start of the command)
NO_FOLDER = "The folder the Trainer downloads runs to is not there. Connect its drive, or choose another one in the Fleet tab."
THEIRS = "The machine of the training was started again by hand, so it is not used for the next step."
NOT_HELD = "The machine of the training is not running any more, so it cannot be used for the next step."
RUN_AGAIN = "run this step again"  # what gets the files of a machine that the user has started
NO_KEY = "There is no vast.ai key on this PC. Add it in the Trainer's Rent GPUs tab."
NO_SSH = "This PC has no ssh key to reach a rented machine with. Add one in the Trainer's Rent GPUs tab."


# ---- what goes there and what comes back ------------------------------------------------------------------------------


def choices(plan) -> dict:
    """How each model file of a plan gets there: the standard file it is known as is downloaded by the machine, every
    other one is sent from this PC."""
    return {f["path"]: {"how": "standard" if f.get("standard") else "upload"} for f in plan.files if f.get("kind") != "link"}


def sizes(cfg, plan, pictures: int) -> dict:
    """GB: {"send": what this PC uploads, "fetch": what the machine downloads by itself, "back": what is downloaded to
    this PC, "disk": what the machine needs}. The uploads are measured, the rest is worked out from the settings and
    rounded up: it decides which offers' prices for traffic fit the approval."""
    from . import runplan
    from .app import guide, vastmodel

    sent = [f for f in plan.files if f.get("kind") != "link" and not f.get("standard")]
    send = (sum(int(d.get("bytes") or 0) for d in plan.datasets if d.get("kind") != "hf_zip")
            + sum(int(f.get("bytes") or 0) for f in sent)) / 1e9
    fetch = SETUP_GB + (sum(int(d.get("bytes") or 0) for d in plan.datasets if d.get("kind") == "hf_zip")
                        + sum(int(f.get("bytes") or 0) for f in plan.files if f.get("kind") == "link")) / 1e9
    keys = {k[-1] if isinstance(k, (list, tuple)) else k for f in plan.files if f in sent or f.get("kind") == "link"
            for k in f.get("keys") or []}
    if not keys & {"transformer_file", "transformer_link", "model_path"}:
        fetch += float(guide.model_gb_row(cfg).get("bf16") or vastmodel.MODELS_GB)
    if not {"text_encoder_file", "vae_file"} <= keys:
        fetch += vastmodel.ENCODERS_GB
    try:
        state = runplan.adapter_gb(cfg)
        save = state * runplan.WEIGHT_BYTES / runplan.bytes_per_param(cfg.optimizer, bool(cfg.lora_ema))
    except Exception as e:  # noqa: BLE001 - (a family it cannot count)
        jr.log(f"the size of a save is not known: {type(e).__name__}: {e}")
        state = save = 0.0
    save, state = save or 0.5, state or 2.0
    steps, every = int(cfg.steps or 0), int(cfg.save_every or 0)
    if getattr(cfg, "save_every_unit", "steps") == "epochs":
        every *= max(1, pictures)
    count = (min(steps // every, 500) if every > 0 else 0) + 1 + len(jt.BEST_IDS)
    back = save * count + state + 1.0  # (1: logs, sample and probe pictures)
    return {"send": send, "fetch": fetch, "back": back, "saves": count,
            "disk": send + fetch + back + vastmodel.SPARE_GB}


def reasons(plan, but=()) -> list[tuple[str, str]]:
    """Why a plan cannot be sent, as problems."""
    return [("missing", f"This cannot be sent to a rented machine: {b['reason']}: {Path(str(b['path'] or b['key'])).name}")
            for b in plan.blockers if b["key"] not in but]


def upload_names(v, plan) -> list[tuple[str, str]]:
    from pathlib import PurePath

    out = []
    for path, how in choices(plan).items():
        name = PurePath(path).name
        if how["how"] == "upload" and not v.plan.remote_ok(f"models/sent/{'0' * 12}/{v.send.rulz_files.clean_name(name)}"):
            out.append(("bad-request", f"A rented machine would not accept the name of this file: {name}"))
    return out


def room_problem(size: dict, disk_gb: float) -> list[tuple[str, str]]:
    if size["disk"] <= disk_gb:
        return []
    return [("over-limit", f"The rented machine needs about {math.ceil(size['disk'])} GB of disk for this, and the approval "
                           f"has {disk_gb:g} GB.")]


def leaves(plan, pictures: int, captions: int, size: dict) -> list[str]:
    """What leaves this PC, for the person who approves it."""
    sent = [f"{pictures} picture{'' if pictures == 1 else 's'} and {captions} caption{'' if captions == 1 else 's'}"]
    files = [f"{Path(p).name}" for p, how in choices(plan).items() if how["how"] == "upload"]
    if files:
        sent.append("these model files of this PC: " + jr.some(files, 20))
    out = [f"Leaves this PC for the rented machine: {' and '.join(sent)}, about {jr.size_text(size['send'] * 1e9)} in all."]
    out.append(f"The machine downloads about {math.ceil(size['fetch'])} GB by itself (the Trainer and the model), and about "
               f"{size['back']:.1f} GB come back to this PC: up to {size['saves']} saves, the newest training state, samples "
               "and logs.")
    return out


# ---- the check --------------------------------------------------------------------------------------------------------


def account_problems(v) -> list[tuple[str, str]]:
    """What a rent needs on this PC and on the account. It only asks vast.ai, and a vast.ai that does not answer is no
    problem yet: the step asks again before it rents."""
    market = jr.market(v)
    if not market.api.key:
        return [("missing", NO_KEY)]
    out = []
    if not market.which("ssh"):
        out.append(("missing", "The program ssh was not found on this PC. It is an optional feature of Windows (OpenSSH "
                               "Client)."))
    market.api.sleep = lambda seconds: None  # (`check` has 60 seconds in all: no waiting between tries)
    began = time.monotonic()
    try:
        market.api.current_user()
        state = market.ssh_key_state() if time.monotonic() - began < SLOW else "on_account"  # (run() looks again)
    except v.market.MarketError as e:
        if e.kind in ("auth", "no-key"):
            out.append(("missing", "vast.ai refuses the key of this PC. Set another one in the Trainer's Rent GPUs tab."))
        else:
            rj._say("note", level="warning", message="vast.ai does not answer just now, so its key could not be checked.")
        return out
    if state != "on_account":
        out.append(("missing", NO_SSH if state == "missing" else "The ssh key of this PC is not on your vast.ai account "
                                                                 "yet. Add it in the Trainer's Rent GPUs tab."))
    return out


def check(request: dict, source) -> rj.Check:
    s, rental = request["settings"], request["where"]["rental"]
    dataset = str(source.folder) if source is not None else str(jc.output() / "_workflow_check")
    try:
        cfg, _ = jt.build(s, dataset, s["name"])
    except rj.JobError as e:
        return rj.Check([(e.code, e.message)])
    problems = [("bad-request", m) for m in jt.refusals(cfg)]
    if problems:
        return rj.Check(problems)
    problems = jt.start_problems(cfg, files=False)
    v = jr.modules()
    config = {k: x for k, x in cfg.to_dict().items() if k not in ("datasets", "dataset_dir")}
    plan = v.plan.plan_send(config, jc.ROOT, gpus=1, links={}, drive=False)
    problems += reasons(plan, but=v.plan.LINK_KEYS) + upload_names(v, plan)  # (a link is asked when the step runs)
    size, pictures, captions = 0, 0, 0
    for i in source.items if source is not None else ():
        pictures += 1
        captions += bool(i.correction is not None or i.data.get("caption"))
        try:
            size += source.folder.joinpath(*i.file.split("/")).stat().st_size
        except OSError:
            pass
    need = sizes(cfg, plan, pictures)
    need["send"] += size / 1e9
    need["disk"] += size / 1e9
    problems += room_problem(need, rental["diskGb"])
    if source is not None:
        for text in leaves(plan, pictures, captions, need):
            rj._say("note", level="info", message=text)
    else:
        rj._say("note", level="info", message="The pictures and captions of the dataset are sent to the rented machine. How "
                                              "much that is, is known once the step before is done.")
    if v.plan.config_links(config):
        rj._say("note", level="info", message="The model link of these settings is checked when the step starts.")
    if jr.build(v).fleet.pulls_missing() is not None:
        problems.append(("missing", NO_FOLDER))
    problems += account_problems(v)
    return rj.Check(problems, vram_mb=0, disk_mb=int((size / 1e9 * 2 + need["back"] * 2) * 1024) + 1)


# ---- a machine that is far too slow -----------------------------------------------------------------------------------


def piece(stage: str) -> tuple[str, float | None, float | None]:
    """(file, GB that are there, GB in all) of a stage that begins with DOWNLOADING; None for what it does not say. The forms
    are downloads.py's: "Downloading x: 1.02 / 9.35 GB", "...: 512 / 900 MB", "...: 512 MB", "...: attempt 2 of 4 (why)",
    "x...", "x from Hugging Face (repo)..."."""
    text = stage.removeprefix(DOWNLOADING).strip()
    found = re.fullmatch(r"(.*): (?:(\d+(?:\.\d+)?) / )?(\d+(?:\.\d+)?) ([GM])B(?: \(\d+%\))?", text)
    if found:
        one = 1.0 if found[4] == "G" else 1000.0
        last = float(found[3]) / one
        return found[1], last if found[2] is None else float(found[2]) / one, None if found[2] is None else last
    return re.sub(r"(: attempt \d+ of \d+.*| from Hugging Face \(.*\)\.\.\.|\.\.\.)$", "", text), None, None


def trained(rec: dict) -> bool:
    """The run has trained, by the Fleet's record or the machine's own words. (Its `step` says nothing: it counts cached
    pictures as well, and a run that goes on from a state starts above 0.)"""
    return rec.get("loss") is not None or rec.get("avg_loss") is not None or str(rec.get("stage") or "").startswith("training")


class Download:
    """How fast the machine of one key gets the model. The run fetches it in several files, with other work between them;
    only the time in which it says that it downloads counts. `planned`: GB in all, None when that is not known."""

    def __init__(self, key: str, planned: float | None, hours: float):
        self.key, self.planned, self.most = key, planned, hours * 3600 / 2
        self.trained = False  # ever: from then on nothing is measured
        self.polled = None  # the look that was last counted or passed over
        self.spent = 0.0  # seconds of downloading in all
        self.before = self.whole = 0.0  # GB of the files before this one; of this one
        self.name = self.size = None
        self.anew()

    def anew(self) -> None:
        """The rate starts anew, and the time since the last look does not count."""
        self.at, self.points, self.began, self.slow = None, [], self.spent, 0

    @property
    def allowed(self) -> float:
        """Seconds of downloading in all."""
        if self.planned is None:
            return self.most
        return min(SETTLE + max(self.planned, self.before + self.whole) / FAST, self.most)

    def look(self, at: float, stage: str) -> str | None:
        """One look at the run, made at `at`. Answers what is wrong when the machine is far too slow, twice in a row."""
        if not stage.startswith(DOWNLOADING):
            return self.anew()
        if self.at is not None:
            if 0 < at - self.at <= GAP:
                self.spent += at - self.at
            else:
                self.anew()
        self.at = at
        name, have, size = piece(stage)
        less = have is not None and bool(self.points) and have < self.points[-1][1]
        if name != self.name or (less and size != self.size):  # another file
            self.before, self.whole, self.name, self.size = self.before + self.whole, 0.0, name, None
            less = True
        if less:
            self.points, self.began, self.slow = [], self.spent, 0
        self.size = self.size if size is None else size
        self.whole = max(self.whole, size or have or 0.0)
        why = self.verdict(have)
        self.slow = self.slow + 1 if why else 0
        return why if self.slow >= 2 else None

    def verdict(self, have: float | None) -> str | None:
        rate = needs = None
        if have is not None:
            self.points.append((self.spent, have))
            while len(self.points) > 1 and self.points[1][0] <= self.spent - WINDOW:
                del self.points[0]
            since, had = self.points[0]
            if self.spent - since >= WINDOW:
                rate = (have - had) / (self.spent - since)
                if self.size is not None:
                    needs = (self.size - have) / rate if rate > 0 else 0.0 if have >= self.size else math.inf
        left = self.allowed - self.spent
        if needs is not None and self.size >= BIG and needs > max(left, NEARLY):
            return f"downloaded the model at only {rate * 1000:.1f} MB/s"
        if left <= 0 and self.spent - self.began >= WINDOW and (needs is None or needs > NEARLY):
            return f"was not through with the download of the model after {self.spent / 60:.0f} minutes"
        return None


# ---- the step ---------------------------------------------------------------------------------------------------------


class Rented(jt.Train):
    files_here = False

    def __init__(self, job: rj.Job):
        super().__init__(job)
        self.approval = job.request["where"]["rental"]
        self.r = jr.rentals(job)
        self._stop_sent = -1e18
        self.why = "The machine that fitted was not there any more"  # why the last rent did not happen
        self.download: Download | None = None  # of the key that is followed
        self.seen: dict | None = None  # {"key", "step", "since", "last"}: how long the send was watched in its step, without a gap
        self.mine: dict[str, float] = {}  # the keys this command rented under, and when (jr.clock)
        # What the machines that this command rented and gave up have cost, at most. (Only those: before every start of the
        # command the launcher works out mostCost anew, over all rentals of the workflow.)
        self.spent = 0.0
        self.replaced = self.lates = 0  # machines given up; those in a row that were not ready in time
        self.gone = ""  # which machine was given up last, for a person
        self.reasons: dict[str, str] = {}  # what this command measured of the machine of a key
        self._kill_sent = -1e18

    # -- the runs of this step's rentals

    def runs(self) -> list[dict]:
        data = jc.read_json(self.job.out / ".work" / RUNS) or {}
        return [r for r in data.get("runs") or [] if isinstance(r, dict) and r.get("folder")]

    def remember(self, key: str, rec: dict | None) -> None:
        """Where the files of this key's run arrive on this PC, kept even when the app forgets the send. It follows a downloads
        folder that was moved."""
        if rec is None:
            return
        folder, runs = str(self.r.fleet.pull_folder(rec)), self.runs()
        old = next((r for r in runs if r["key"] == key), None)
        if old is not None and Path(old["folder"]).is_dir() and not Path(folder).is_dir():
            return
        mine = {"key": key, "folder": folder, "from": old.get("from") if old else self.job.long.app.get("from")}
        if mine != old:
            jc.write_json(self.job.work / RUNS, {"runs": [mine if r is old else r for r in runs] + ([] if old else [mine])})

    def look_up(self, key: str) -> dict | None:
        """The app's record of this key's run, after remember()."""
        try:
            rec = self.r.run(self.r.send(key, 0))
            self.remember(key, rec)
            return rec
        except (Exception, SystemExit) as e:  # noqa: BLE001 - (a file could not be read or written: what was known counts)
            jr.log(f"{type(e).__name__}: {e}")
            return None

    def folder(self, key: str) -> Path | None:
        return next((Path(r["folder"]) for r in self.runs() if r["key"] == key), None)

    def found(self, key: str) -> list[tuple[str, Path]]:
        """The saves of this key's run, and of the runs before it up to the state it went on from."""
        runs = self.runs()
        n = next((n for n, r in enumerate(runs) if r["key"] == key), None)
        if n is None:
            return []
        out = jt.saves(Path(runs[n]["folder"]))
        upto = runs[n].get("from")
        for r in reversed(runs[:n]):
            if upto is None:
                break
            have = {sid for sid, _ in out}
            out = [(sid, p) for sid, p in jt.saves(Path(r["folder"])) if sid.startswith("step-") and sid not in have
                   and int(sid[5:]) <= upto] + out
            upto = None if r.get("from") is None else min(upto, r["from"])
        steps = sorted((x for x in out if x[0].startswith("step-")), key=lambda x: x[0])
        return steps + [x for x in out if not x[0].startswith("step-")]

    # -- the newest training state, which a new job goes on from

    def goes_on(self, key: str) -> bool:
        """What is here of the run is no result: a new job goes on from its newest state."""
        folder = self.folder(key)
        st = jt.read_status(folder) if folder is not None else {}
        return not jt.finished(st) or self.cut_short(folder, st)

    def note_state(self, key: str, rec: dict | None) -> None:
        """Writes down which state is the newest on the machine, once the run is over: a stopped machine cannot be asked."""
        if rec is None or rec.get("state") in ("running", "lost") or not self.goes_on(key) or self.state_there(key) is not None:
            return
        early = not rec.get("states_final") and self.r.fleet.now() - (rec.get("seen_ended_at") or self.r.fleet.now()) < SETTLED_STATE
        try:
            if rec.get("states_final"):  # (the Fleet has fetched it, or was told that there is none)
                step = max((s["step"] for s in rec.get("states_pulled") or [] if isinstance(s.get("step"), int)), default=None)
            else:
                step = self.r.newest_state(rec)
            jc.write_json(self.job.work / STATE, {"key": key, "step": step, "early": early})
        except (Exception, SystemExit) as e:  # noqa: BLE001 - (asked again at the next look)
            jr.log(f"the machine's training states could not be listed: {type(e).__name__}: {e}")

    def state_there(self, key: str) -> dict | None:
        """note_state()'s answer. None: the machine could not say it, or only so early that its last state may be missing."""
        there = self.state_seen(key)
        return there if there is not None and not there.get("early") else None

    def state_seen(self, key: str) -> dict | None:
        """The same, an early answer too: at least that state is there."""
        data = jc.read_json(self.job.out / ".work" / STATE) or {}
        return data if data.get("key") == key and "step" in data else None

    def lacks_state(self, key: str) -> bool:
        """The machine has a newer state than this PC, for certain."""
        there, folder = self.state_seen(key), self.folder(key)
        if there is None or there["step"] is None:
            return False
        here = jt.newest_state(folder) if folder else None
        return here is None or int(here.name[6:]) < there["step"]

    def fetch_state(self, key: str, view: dict | None, unknown: bool = False) -> None:
        """The newest state from a machine that runs, when it is not here. `unknown`: also when it could not say which it is."""
        asked = self.state_there(key) is not None
        if view is not None and (self.lacks_state(key) or (unknown and not asked)):
            self.downloads(key, view, ["states"], jr.WORK_WAIT, lambda got: self.lacks_state(key) if asked else not got)

    def newest_is_here(self) -> None:
        """Before a new job goes on from what is here. files-missing while the last machine still has a newer state: it would
        be paid for twice. A note when nobody can say it, or when that state is gone."""
        r, runs = self.r, self.runs()
        key = runs[-1]["key"] if runs else None
        rental = r.known(key) if key else None
        if rental is None:
            return
        if self.lacks_state(key):
            what = f"The newest saved state of the training (step {self.state_seen(key)['step']}) is not on this PC"
            if rental["state"] == "stopped":
                raise rj.JobError("files-missing", f"{what}, only on the stopped machine. {r.price_text(key)} {r.how(RUN_AGAIN, 'it')} "
                                                   "To go on without it, delete the machine there.")
            self.job.note(f"{what}, and its machine does not exist any more.", "warning")
        elif self.state_there(key) is None and rental["state"] == "stopped":
            self.job.note("The stopped machine could not say whether it has a newer saved state of the training than this PC.",
                          "warning")

    def carry(self) -> Path | None:
        """The newest whole training state of this step's earlier rentals on this PC."""
        for r in self.runs():
            self.look_up(r["key"])
        for r in reversed(self.runs()):
            state = jt.newest_state(Path(r["folder"]))
            if state is not None:
                return state
        return None

    # -- the run

    def run(self) -> dict:
        long = self.job.long
        key = long.key
        jr.resumed(self.job)
        if long.open:
            if self.r.known(key) is None:
                self.call_off(key)
                long.ended()
            else:
                got = self.follow(key)
                if got is not None:
                    return got
        elif key is not None:
            got = self.again(key)
            if got is not None:
                return got
        return self.rent()

    def call_off(self, key: str) -> None:
        """A command that was killed between asking and recording the rental: the rent goes out after the record, so it was
        not sent. What the app still has of it is closed, and a machine that is there all the same is stopped."""
        r = self.r
        if r.surely(key) is None:
            return
        r.ask_end(key, "stop")
        began = jr.clock()
        while True:
            r.beat()
            try:
                i = r.intent(key)
                if i is not None and i["state"] == "unresolved":
                    r.market.dismiss_intent(i["label"])
                elif i is None:
                    got = r.record(key)
                    if got is not None and got["instance"] is not None:
                        r.sync(key)
                        r.settle(key, END_WAIT, "Stopping the rented machine", stopping=True)
                        return
                    view = r.surely(key)
                    if (got is None or got["state"] == "none") and (view is None or view["state"] in r.v.send.FINAL):
                        return
            except (rj.JobError, rj.Stopped):
                raise
            except (Exception, SystemExit) as e:  # noqa: BLE001 - (a file of the app could not be read or written just now)
                jr.log(f"{type(e).__name__}: {e}")
            if jr.clock() - began >= CALL_OFF:
                if r.m.holder is None:
                    raise rj.JobError("busy", jr.HUNG, retry=True)
                r.unclear(key)
            self.job.progress("Making sure that no machine was rented")
            jr.pause(self.job, jr.BEAT)

    def not_sent(self, key: str) -> None:
        """Nothing was rented under this key, for certain: the key is closed, and so is the send the app may still have of it
        (it would refuse the next one of the same name)."""
        job, r, asked, began = self.job, self.r, False, jr.clock()
        if r.known(key) is not None:
            job.rental(key, state="none")
        while True:
            try:
                view = r.send(key)
                if view is None or view["state"] in r.v.send.FINAL:
                    break
                if not asked:
                    r.m.end_rental(key, "stop")
                    asked = True
                r.beat()
            except (jr.Unreadable, rj.JobError):
                pass
            except (Exception, SystemExit) as e:  # noqa: BLE001
                jr.log(f"{type(e).__name__}: {e}")
            if jr.clock() - began >= CLOSE_WAIT:
                break  # (the next send of this name is `busy` then)
            jr.pause(job, jr.BEAT)
        job.long.ended()

    def wind_up(self, key: str) -> dict:
        """Stops the machine of a training that is over, unless it is being ended already: a delete that is under way goes on
        (once it is stopped, nobody can delete it any more). One that was started again after its ending is ended once more,
        as approved. Answers the ending."""
        r, e = self.r, self.r.ending(key)
        if self.came_back(key, e) and self.approval["then"] == "delete":
            return r.finish(key, "delete", AFTER_WAIT, "Ending the rented machine")
        if e is not None and not self.came_back(key, e):
            return r.settle(key, AFTER_WAIT, "Ending the rented machine")
        return r.finish(key, "stop", AFTER_WAIT, "Stopping the rented machine")

    def came_back(self, key: str, e: dict | None) -> bool:
        """The machine runs although its ending `e` is over: the user started it."""
        return e is not None and e["state"] != "going" and self.r.sync(key)["state"] not in jr.SETTLED

    def bring_home(self, key: str, fetch: bool = True) -> None:
        """The machine of a training that is over runs again: the user started it, so that its files can be fetched. They are,
        then it is ended as approved. The job is open meanwhile: job.json says that the machine runs, and a command that is
        killed here goes on here. rental-left when the user works on it. `fetch` False: everything is here already."""
        r = self.r
        r.reopen()
        if r.known(key).get("held"):
            self.job.rental(key, held=False)
        view = r.send(key, 0)
        if view is None:
            r.adrift(key)
        else:
            r.sync(key)
            e = r.ending(key)
            if fetch and (e is None or e["state"] != "going"):  # (else its files are being compared already, and the missing ones fetched)
                self.fetch_all(key, view)
            self.wind_up(key)
        self.job.long.ended()

    def fetch_all(self, key: str, view: dict) -> None:
        """Every file of the run that is not here, from a machine that runs again, as far as the app fetches such files."""
        job, r, began = self.job, self.r, jr.clock()
        while True:
            r.beat()
            rec = self.look_up(key)
            if rec is None:
                return  # (no run was started there)
            if rec.get("state") not in ("running", "lost") or r.sync(key)["state"] in jr.SETTLED or \
                    jr.clock() - began >= ANSWER_WAIT:
                break
            job.progress("Waiting for the rented machine to answer")
            jr.pause(job, jr.BEAT)
        self.note_files(key, rec)
        self.note_state(key, rec)
        self.fetch_rest(key, view, rec, every=True)
        if self.goes_on(key):
            self.fetch_state(key, view, unknown=True)

    def again(self, key: str) -> dict | None:
        """An ended job of this step: its result when its run finished, None when a new job goes on."""
        r = self.r
        rental = r.known(key)
        if rental is None or rental["state"] == "none":
            return None
        config = self.job.out / "config.yaml"
        # .work is removed only once result.json was written: this step was done, and its files are all here
        complete = not self.runs() and bool(self.job.finished) and config.is_file()
        try:
            r.beat()
        except rj.JobError as e:  # (an older program runs the sends: it is only in the way of a machine that runs)
            if rental.get("held"):
                raise
            jr.log(e)
        if rental.get("held"):  # (the runner may have ended the machine since)
            rental = r.sync(key)
        dropped = bool(rental.get("held")) and not (r.held(key) and self.in_hours(rental))
        theirs = complete and dropped and rental["state"] not in jr.SETTLED and r.released(key)
        if theirs:  # (it was at rest after the hold, and the user started it since. An ended job cannot say that it runs)
            self.job.rental(key, state="stopped", held=False)
        elif dropped or (not complete and rental["state"] == "stopped" and r.awake(key)):
            # (no test can use it: its hours are used up, the app has begun to end it, or the user started it again. Of a step
            # that was done nothing is missing: the user started its machine for something else, and it is left alone)
            self.bring_home(key, fetch=not complete)
        rental = r.known(key)
        if complete:
            if dropped:
                self.job.note(THEIRS if theirs else NOT_HELD, "warning")
            return {"best": "best" if "best" in self.job.finished else None,
                    "config": {"file": "config.yaml", "sha256": rj._hash(config)}}
        rec = self.look_up(key)
        folder = self.folder(key)
        st = jt.read_status(folder) if folder is not None else {}
        finished = (jt.finished(st) or bool(rec and rec.get("state") == "done")) and not (
            folder is not None and self.cut_short(folder, st))
        found = self.found(key)
        if rental.get("held"):
            if finished and found:
                return self.take(key, folder, st, found)
            # a Stop cut the training short and nobody ended its machine: never a result, and never two machines at a time
            self.fetch_state(key, r.send(key, 0))
            self.wind_up(key)
        if not finished:
            return None
        e = r.ending(key) or {}
        self.all_here(key, e, rec, found)
        if dropped:
            self.job.note(NOT_HELD, "warning")
        return self.take(key, folder, st, found)

    # -- did everything arrive

    def note_files(self, key: str, rec: dict | None) -> None:
        """Writes down what the run made on the machine, once it is over: a stopped machine cannot be asked any more."""
        if rec is None or rec.get("state") in ("running", "lost") or self.files(key) is not None:
            return
        try:
            jc.write_json(self.job.work / FILES, {"key": key, "files": self.r.listing(rec)})
        except (Exception, SystemExit) as e:  # noqa: BLE001 - (asked again at the next look)
            jr.log(f"the machine's files could not be listed: {type(e).__name__}: {e}")

    def files(self, key: str) -> dict | None:
        data = jc.read_json(self.job.out / ".work" / FILES) or {}
        return data.get("files") if data.get("key") == key and isinstance(data.get("files"), dict) else None

    def lost(self, key: str) -> tuple[list[str], list[str]]:
        """(saves, other files) of the run that are not on this PC. Without the machine's list only the last save is known to
        have been made. A log may have grown since, so only a save has to have its size."""
        folder, files = self.folder(key), self.files(key)
        if folder is None:
            return [], []
        if files is None:
            last = f"{folder.name}.safetensors"
            return ([] if (folder / last).is_file() else [last]), []
        saves, others = [], []
        for name, size in files.items():
            path, save = folder.joinpath(*name.split("/")), name.endswith(".safetensors")
            if not path.is_file() or (save and path.stat().st_size != size):
                (saves if save else others).append(name)
        return saves, others

    def all_here(self, key: str, e: dict, rec: dict | None, found: list) -> None:
        """After a finished training whose machine has been ended: files-missing when a save is not here, a warning for
        another file."""
        r, name = self.r, f"{(rec or {}).get('job') or ''}/"
        saves, others = self.lost(key)
        old = e.get("missing") or []
        still = [m for m in old if not self.arrived(key, m)]  # (what the ending said may be a while ago)
        told = {m["path"].removeprefix(name) for m in still}
        more = [{"path": n} for n in saves + others if n not in told]
        e = {**e, "missing": still + more, "missing_count": (e.get("missing_count") or 0) - len(old) + len(still) + len(more)}
        gone = [m["path"] for m in e["missing"] if m["path"].endswith(".safetensors") and "/state_" not in m["path"]]
        if gone or not found or (rec and rec.get("pull_error") and self.files(key) is None):
            r.files_missing(key, e, RUN_AGAIN)
        r.tell(e, key)
        if self.files(key) is None and r.known(key)["state"] == "stopped" and e.get("then") != "delete":
            self.job.note("It could not be compared whether every other file of the training came to this PC before its machine "
                          "stopped.", "warning")

    def arrived(self, key: str, m: dict) -> bool:
        """A file that an ending named as missing is on this PC by now, whole. (Its folder is the one the run's own is in.)"""
        folder = self.folder(key)
        path = folder and folder.parent.joinpath(*m["path"].split("/"))
        return bool(path and path.is_file() and m.get("size") == path.stat().st_size
                    and not str(m.get("why") or "").startswith("different"))

    # -- a machine

    def rent(self) -> dict:
        """Looks for a machine within the approval, rents it and sends the training: again and again with a new key while
        vast.ai definitely refuses, for lookHours in all."""
        job, r = self.job, self.r
        cfg, config, plan, need = self.prepare()
        until = jr.now() + self.approval["lookHours"] * 3600
        while True:
            offer = self.offer(need, until)
            key = self.send(cfg, config, plan, need, offer)
            if key is not None:
                got = self.follow(key)
                if got is not None:
                    return got
                if jr.is_slow(job, key):
                    return self.rent()  # (it was given up: the time to look for another one starts anew)
            if jr.now() >= until:
                self.no_offer(self.why)
            r.beat()
            jr.pause(job, LOOK)

    def prepare(self):
        """The settings with this PC's paths (kept in .work), what is sent of it, and the sizes."""
        job, v = self.job, self.r.v
        if self.r.fleet.pulls_missing() is not None:
            raise rj.JobError("missing", NO_FOLDER)
        state = self.carry()
        self.newest_is_here()
        if state is not None:
            job.note(f"The training goes on from step {int(state.name[6:])}, on a machine that is rented now.", "info")
        elif self.runs():
            job.note("The training starts again from the beginning: no saved state of it is on this PC.", "info")
        cfg = self.config(self.s["name"], str(state) if state is not None else "")
        problem = v.send.job_name_problem(cfg.job_name)
        if problem:
            raise rj.JobError("bad-request", f"The name of the training cannot be used: {problem}.")
        cfg.save(job.work / CONFIG)
        config = cfg.to_dict()
        links = v.plan.check_links(config)  # (asks Civitai or Hugging Face when a model is a link)
        for found in links.values():
            if found.get("error"):
                raise rj.JobError("missing", f"The model link of the training settings cannot be used: {found['error']}")
        plan = v.plan.plan_send(config, jc.ROOT, gpus=1, links=links, drive=False)
        need = sizes(cfg, plan, len(job.source.items))
        for code, message in reasons(plan) + upload_names(v, plan) + room_problem(need, self.approval["diskGb"]):
            raise rj.JobError(code, message)
        for text in plan.notes:
            job.note(text, "info")
        self.came_from = int(state.name[6:]) if state is not None else None
        return cfg, config, plan, need

    def free(self) -> float:
        """What is left of the approved money for another machine."""
        return max(0.0, self.approval["mostCost"] - self.spent)

    def limits(self, need: dict, key: str | None = None) -> dict:
        try:
            return self.r.v.market.approval_limits({**self.approval, "mostCost": self.free()} if self.spent else self.approval,
                                                   need["send"] + need["fetch"], need["back"], key)
        except self.r.v.market.MarketError as e:
            raise rj.JobError("bad-request", e.message) from None

    def no_offer(self, why: str):
        hours = self.approval["lookHours"]
        other, within = "other " if self.gone else "", f" in {hours:g} hours" if hours else ""
        raise rj.JobError("no-offer", f"No {other}machine within the approval could be rented{within}. "
                                      f"{why.rstrip('.')}.{self.gone}", retry=True)

    def no_money(self):
        raise rj.JobError("over-limit", "The rented machine was too slow, and no money is left for another one: only "
                                        f"${self.free():.2f} of the approved ${self.approval['mostCost']:.2f} is still free.")

    def refused(self, e) -> str:
        """A definite no of vast.ai or of the money rules, as a sentence; JobError when looking on cannot help."""
        if e.kind in ("auth", "no-key", "ssh"):
            raise rj.JobError("missing", NO_KEY if e.kind == "no-key" else e.message)
        if e.kind == "bad":
            raise rj.JobError("failed", e.message)
        return e.message

    def offer(self, need: dict, until: float):
        """The offer to rent, looked for until one fits."""
        job, r, said = self.job, self.r, None
        while True:
            job.check_stop()
            r.beat()
            job.progress("Looking for a machine to rent")
            if self.spent and self.free() <= self.approval["mostTraffic"]:
                self.no_money()
            try:
                got = r.market.choose(self.limits(need), slow=jr.slow_ones(job))
            except r.v.market.MarketError as e:
                why = self.refused(e)
            else:
                if got["offer"] is not None:
                    return got["offer"]
                if self.spent and any(x["code"] == "cost" for x in got["refused"]):  # (all that would fit costs too much now)
                    self.no_money()
                whys = [x["why"] for x in got["refused"]]
                why = f"{len(whys)} were offered; most often: {max(set(whys), key=whys.count)}" if whys else \
                    "vast.ai offers none of the approved graphics cards now"
            if jr.now() >= until:
                self.no_offer(why)
            if why != said:
                said = why
                job.note(f"No machine fits the approval yet. {why.rstrip('.')}. It is looked for again every minute.", "waiting")
            jr.pause(job, LOOK)

    def send(self, cfg, config: dict, plan, need: dict, offer) -> str | None:
        """Rents the offer under a new key and hands the training to the app's sender. Answers the key, or None when
        vast.ai definitely did not rent. job.json knows the rental before the rent is sent (asked)."""
        job, r, long = self.job, self.r, self.job.long
        SendError, MarketError = r.v.send.SendError, r.v.market.MarketError
        r.make_room()
        # (the machine, its host and what it will download: a Resume may have to give it up)
        about = {"from": self.came_from, "machine": jr.number(offer.machine_id), "host": jr.number(offer.host_id),
                 "fetch": round(need["fetch"] - SETUP_GB, 3)}
        key = long.ask(job=cfg.job_name, **{k: v for k, v in about.items() if v is not None})
        self.mine[key] = jr.clock()

        told = []

        def asked(record: dict) -> None:
            job.check_stop()
            job.rental(key, **{**{k: record[k] for k in jr.FIELDS}, "gpu": (str(record["gpu"]).strip() or "GPU")[:60]})
            told.append(key)
        job.progress("Renting a machine")
        try:
            r.m.rent_and_send(cfg.job_name, config, jc.ROOT, offer=offer, limits=self.limits(need, key),
                              then=self.approval["then"], on_asked=asked, choices=choices(plan), links=plan.links)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            jr.log(f"{getattr(e, 'kind', type(e).__name__)}: {getattr(e, 'message', e)}")
            # The rent is sent right after the rental was recorded. So nothing was rented for certain only when that was not
            # reached, or when vast.ai or the app says a definite no. After anything else (a file of the app that could not be
            # written once the answer was there) the machine may run: the follower finds out.
            if told and not (isinstance(e, MarketError) and e.definite):
                return key
            self.not_sent(key)
            job.check_stop()
            if isinstance(e, MarketError):
                if e.kind == "aborted":
                    raise rj.JobError("failed", "The rental could not be written down, so nothing was rented.") from None
                self.why = self.refused(e)
                job.note(f"Nothing was rented: {self.why}", "info")
                return None
            if isinstance(e, SendError):
                busy = isinstance(e, r.v.send.SendBusy) or "already being sent" in str(e)
                raise rj.JobError("busy" if busy else "failed", str(e), retry=busy) from None
            raise
        return key

    # -- following it

    def follow(self, key: str) -> dict | None:
        """Follows the send of a key to its end; answers the summary, or None when no machine was rented under it or it was
        given up as too slow (the job is ended then). Stopped passes."""
        job, r, rested = self.job, self.r, None
        while True:
            job.check_stop()
            r.beat()
            rental = r.sync(key)
            try:
                view = r.send(key, UNREAD_WAIT)
            except jr.Unreadable:
                job.progress("The Trainer's record of the rented machines cannot be read just now")
                jr.pause(job, jr.BEAT)
                continue
            if view is None:
                r.adrift(key)
                job.long.ended()
                if r.known(key)["state"] == "none":
                    return None
                raise rj.JobError("job-lost", "The Trainer has no record of this training on the rented machine any more. "
                                              "The machine is not running.")
            if job.long.state == "asked" and rental["instance"] is not None:
                job.long.started()
            if r.searching(key):
                job.progress("Looking on vast.ai whether the machine was rented")
            elif rental["state"] == "none":
                job.long.ended()
                job.note("The machine was not rented.", "info")
                return None
            else:
                rec = r.run(view)
                self.remember(key, rec)
                self.note_files(key, rec)
                if rental["state"] not in jr.SETTLED:
                    self.note_state(key, rec)
                why = self.useless(key, view, rec, rental)
                if why:
                    if self.give_up(key, view, rec, why):
                        return None
                    rec = r.run(view)
                if view["state"] in r.v.send.FINAL:
                    return self.over(key, view, rec)
                if rental["state"] in jr.SETTLED and r.m.holder is None:
                    rested = jr.clock() if rested is None else rested
                    if jr.clock() - rested >= REST_WAIT:
                        raise rj.JobError("busy", f"The rented machine is stopped. {jr.HUNG}", retry=True)
                else:
                    rested = None
                self.hours(key, rental, view, rec)
                self.say(view, rec)
            jr.pause(job, jr.BEAT)

    # -- a machine that is far too slow

    def watch(self, key: str, view: dict) -> None:
        """Notes how long this command has seen the send in its step without a gap: this PC may have slept."""
        t, w = jr.now(), self.seen
        if w is None or (w["key"], w["step"]) != (key, view["step"]) or not 0 <= t - w["last"] <= GAP:
            self.seen = {"key": key, "step": view["step"], "since": t, "last": t}
        else:
            w["last"] = t

    def watched(self, view: dict) -> bool:
        """The whole step that was too late was watched. Else nobody knows whether it was the machine's fault."""
        began = next((x["started"] for x in view["steps"] if x["key"] == view["late"]), None)
        return bool(began) and self.seen["step"] == view["late"] and self.seen["since"] - began <= GAP

    def meter(self, key: str) -> Download:
        if self.download is None or self.download.key != key:
            planned = self.job.long.app.get("fetch")
            self.download = Download(key, planned if type(planned) in (int, float) else None, self.approval["hours"])
        return self.download

    def useless(self, key: str, view: dict, rec: dict | None, rental: dict) -> str | None:
        """What is wrong with this machine when it has to be ended and another one rented: its start took too long, or its
        download of the model is far too slow. None in every doubt: then the training is followed as ever."""
        r, marked = self.r, jr.is_slow(self.job, key)
        self.watch(key, view)
        ending = r.ending(key)
        if self.came_back(key, ending):  # (the user started it since: its files first)
            return None
        if view["state"] in r.v.send.FINAL and view.get("late") in LATE:
            return LATE[view["late"]] if marked or self.watched(view) else None
        at, meter = self.new_look(key, rec), self.meter(key)
        if rec is None:
            return None
        if marked:
            return self.given_up(key, view, rec, rental, ending, at)
        meter.trained = meter.trained or trained(rec)
        if meter.trained or rec.get("state") != "running" or view["step"] != "run" or ending is not None or \
                view["state"] in r.v.send.FINAL:
            return meter.anew()  # (the stage of a run that has failed stays as it was)
        return (at and meter.look(at, str(rec.get("stage") or ""))) or None

    def new_look(self, key: str, rec: dict | None) -> float | None:
        """When the Fleet last had an answer of the machine, if that is news."""
        meter = self.meter(key)
        snap = self.r.fleet.snapshots().get(str(rec["instance"])) if rec else None
        at = (snap or {}).get("polled")
        if not (snap or {}).get("ok") or not isinstance(at, (int, float)) or at == meter.polled:
            return None
        meter.polled = at
        return at

    def worked(self, key: str, rec: dict) -> bool:
        """The run has trained, or something it made is here."""
        folder = self.folder(key)
        return trained(rec) or folder is not None and bool(jt.saves(folder) or jt.newest_state(folder))

    def given_up(self, key: str, view: dict, rec: dict, rental: dict, ending: dict | None, at: float | None) -> str | None:
        """A machine that was found too slow, by this command or an earlier start of it, and is not ended yet. Its run may
        have gone on since: one that trains, or has made something, is kept. (give_up() asks the machine itself.)"""
        state, why = rec.get("state"), self.reasons.get(key, SLOW_START)
        asked, rests = self.asked(view, ending), rental["state"] in jr.SETTLED
        if asked and not rests and state in ("running", "lost"):
            return why  # (that ending is followed, and the machine asked if its run goes on nevertheless)
        if self.worked(key, rec) or state not in ("running", "lost", "ended"):  # (or it ended by itself)
            return jr.drop_slow(self.job, key)
        if asked:
            return why
        if rests:
            # (a machine that was last seen downloading and stopped since may have trained while this PC was off)
            return why if state == "ended" or rental["state"] == "deleted" else None
        if state == "ended":
            return why if at or view["state"] in self.r.v.send.FINAL else None
        return why if at and state == "running" else None

    @staticmethod
    def asked(view: dict, ending: dict | None) -> bool:
        """The delete of this machine was asked for by the command, which does that only when the run is over there."""
        return ending is not None and ending["then"] == "delete" and view["state"] == "cancelled"

    def made(self, rec: dict) -> bool | None:
        """The machine has a save or a training state that this run made. None: it does not say."""
        try:
            job = rec["job"]
            return any(n.startswith(job) and n.endswith(".safetensors") for n in self.r.listing(rec)) or \
                self.r.newest_state(rec) is not None
        except rj.Stopped:
            raise
        except (Exception, SystemExit) as e:  # noqa: BLE001
            jr.log(f"the machine's files could not be listed: {type(e).__name__}: {e}")
            return None

    def doing(self, rec: dict) -> str | None:
        """Asks the machine itself what this run does. FETCHES: it goes on, is in a download, has not trained and has made
        nothing. WORKS: it trains or has trained, or something of it is there. OVER: it was ended there and has made
        nothing. None: no answer, or anything else."""
        try:
            snap = self.r.look(rec["instance"])
        except rj.Stopped:
            raise
        except (Exception, SystemExit) as e:  # noqa: BLE001
            jr.log(f"{type(e).__name__}: {e}")
            return None
        if not snap.get("ok"):
            return None
        run = snap.get("job") or {}
        line = next((x for x in snap.get("jobs") or [] if x.get("job") == rec["job"]), {})
        goes = bool(snap.get("job_running")) and run.get("job") == rec["job"]
        if trained(line) or goes and trained(run):
            return WORKS
        if not (str(run.get("stage") or "").startswith(DOWNLOADING) if goes else line.get("state") == "ended"):
            return None
        made = self.made(rec)
        return None if made is None else WORKS if made else FETCHES if goes else OVER

    def give_up(self, key: str, view: dict, rec: dict | None, why: str) -> bool:
        """Ends a machine that is too slow, as `delete` whatever was approved for the end: it made nothing. True: it is
        deleted for certain, so that another one may be rented. False: its run is not over, or trains, so the machine is
        followed as before. A JobError when it is ended and nothing else may be rented."""
        job, r, late = self.job, self.r, view.get("late") in LATE
        app, instance = job.long.app, r.known(key)["instance"]
        name = f"Machine {app['machine']} on vast.ai" if app.get("machine") else f"The rented machine {instance}"
        if late:  # (no run was started, and the app ends the machine already)
            jr.add_slow(job, key, app.get("machine"), app.get("host"))
        else:
            self.reasons[key] = why
            over = jr.is_slow(job, key) and (r.sync(key)["state"] in jr.SETTLED or self.asked(view, r.ending(key)))
            if not over and not self.kill_run(key, rec):
                return False
        jr.log(f"{name} {why}")
        e = self.guarded(key, lambda: self.end_slow(key, rec, late))
        if not late and (not jr.is_slow(job, key) or self.worked(key, r.run(view) or rec)):
            jr.drop_slow(job, key)  # (it trained nevertheless: what it made is taken as ever)
            return False
        if key in self.mine:
            self.spent += self.cost(key)
        if r.known(key)["state"] != "deleted":
            self.nothing_there(key)
            job.long.ended()
            text = (e.get("text") or "").rstrip(".") or "vast.ai did not confirm that"
            raise rj.JobError("rental-left", f"{name} {why} and should be deleted, but it is only stopped (rental {instance}). "
                                             f"{text}. {r.price_text(key)}")
        priced = r.price_known(key)
        job.long.ended()
        job.note(f"{name} {why}. It is deleted. Put it on the list of ignored machines if no app should rent it again.", "warning")
        self.lates = self.lates + 1 if late else 0
        if not priced:
            raise rj.JobError("failed", f"{name} {why}. Its price could never be read, so nobody knows what is left of the approved "
                                        "money, and no other machine was rented.")
        if self.lates >= LATES:
            raise rj.JobError("failed", f"{LATES} rented machines, one after the other, were not ready in time. All of them are "
                                        "deleted. A Resume tries it again.", retry=True)
        if self.replaced >= REPLACE:
            raise rj.JobError("failed", f"{REPLACE + 1} rented machines, one after the other, were too slow. All of them are "
                                        "deleted. A Resume looks for others.", retry=True)
        self.replaced += 1
        self.gone = f" {name} was too slow and is deleted."
        return True

    def kill_run(self, key: str, rec: dict) -> bool:
        """Ends the run of a machine that is too slow; the machine is asked right before. True: the run is over there for
        certain, by this kill, or by an earlier one in the machine's own words. Only then may its delete be asked for. False:
        it trains (then it is not given up any more), or nobody knows: it is followed, and judged again at the next look."""
        job, app, marked, says = self.job, self.job.long.app, jr.is_slow(self.job, key), self.doing(rec)
        if says == WORKS:
            jr.drop_slow(job, key)
        if says == OVER and marked:
            return True
        if says != FETCHES:
            self.meter(key).anew()
            return False
        jr.add_slow(job, key, app.get("machine"), app.get("host"))
        if jr.clock() - self._kill_sent < KILL_AGAIN:
            return False
        return self.kill(rec)

    def kill(self, rec: dict) -> bool:
        """Only right after doing() said FETCHES. True: the machine took it."""
        self._kill_sent = jr.clock()
        try:
            self.r.stop_run(rec, kill=True)
        except rj.Stopped:
            raise
        except (Exception, SystemExit) as e:  # noqa: BLE001 - (out of reach just now, or it has just ended)
            jr.log(f"the run could not be ended yet: {type(e).__name__}: {e}")
            return False
        return True

    def end_slow(self, key: str, rec: dict | None, late: bool) -> dict:
        """The end of a machine that is given up; answers the ending. One that was not ready in time is being ended by the app
        already. Else its run is over, and the app's proof decides about the delete."""
        r, text = self.r, "The rented machine is too slow, so it is ended"
        if late or r.sync(key)["state"] in jr.SETTLED:
            return r.settle(key, AFTER_WAIT, text)
        return r.alone(key, self.seeing(r.finishing(key, "delete", AFTER_WAIT, text), key, rec), first=True)

    def seeing(self, waiting, key: str, rec: dict):
        """An ending of a run that is over. While it waits for that run nevertheless, the machine is asked."""
        goes = dict(self.r.v.send.CONDITIONS)["no_job"]
        while True:
            try:
                says = next(waiting)
            except StopIteration as e:
                return e.value
            if goes in str((self.r.ending(key) or {}).get("text")) and jr.clock() - self._kill_sent >= KILL_AGAIN:
                self._kill_sent, does = jr.clock(), self.doing(rec)
                if does == FETCHES:
                    self.kill(rec)
                elif does == WORKS:  # (the ending stops the machine after a while: the run saves first)
                    jr.drop_slow(self.job, key)
                    self.stop_run(rec)
            yield says

    def nothing_there(self, key: str) -> None:
        """For newest_is_here() of the next start: a machine that was stopped cannot be asked any more, and the run that was
        ended there had made no training state."""
        rec = self.look_up(key)
        if rec is None or trained(rec) or rec.get("state") != "ended":
            return
        try:
            jc.write_json(self.job.work / STATE, {"key": key, "step": None, "early": False})
        except OSError as e:
            jr.log(f"{type(e).__name__}: {e}")

    def cost(self, key: str) -> float:
        """What a machine that this command rented has cost by now, at most: whole minutes, and its traffic in full."""
        rental = self.r.known(key)
        ran = max(jr.clock() - self.mine[key], jr.now() - rental["startedAt"] / 1000)  # (this PC's clock may be set)
        return rental["pricePerHour"] * math.ceil(ran / 60) / 60 + rental["mostTraffic"]

    # -- what is shown, and the approved hours

    def say(self, view: dict, rec: dict | None) -> None:
        job = self.job
        stage = str((rec or {}).get("stage") or "training")
        if view["step"] == "run" and rec and rec.get("state") == "running" and stage.startswith(DOWNLOADING):
            # (no `done` and `total`: the launcher shows them as steps of the training. The send's own text counts steps
            # once pictures were cached)
            job.progress(f"Rented machine: {stage}")
            return
        if view["step"] == "run" and rec and rec.get("state") == "running" and rec.get("total") and \
                not stage.startswith("caching") and (rec.get("step") or stage.startswith("training")):
            step, total, eta = int(rec.get("step") or 0), int(rec["total"]), rec.get("eta")
            job.progress(f"Training on the rented machine: step {step} of {total}", done=step, total=total,
                         seconds_left=eta if isinstance(eta, (int, float)) else None)
            return
        row = next((x for x in view["steps"] if x["key"] == view["step"]), None) or {}
        text = f"{row.get('label') or 'Rented machine'}: {row['text']}" if row.get("text") else \
            row.get("label") or "The rented machine is getting ready"
        frac = row.get("frac")
        if isinstance(frac, (int, float)) and 0 <= frac <= 1:
            job.progress(text, done=round(frac * 100), total=100)
        else:
            job.progress(text)

    def stop_run(self, rec: dict) -> None:
        """The Trainer's Stop on the machine: the run saves and ends. Sent again while it goes on."""
        t = jr.clock()
        if t - self._stop_sent < STOP_AGAIN:
            return
        self._stop_sent = t
        try:
            self.r.stop_run(rec)
        except (Exception, SystemExit) as e:  # noqa: BLE001 - (out of reach just now, or it has just ended)
            jr.log(f"the run could not be stopped yet: {type(e).__name__}: {e}")

    def hours(self, key: str, rental: dict, view: dict, rec: dict | None) -> None:
        """Ends the training when the approved hours are over."""
        left = self.r.seconds_left(rental)
        if left is None or left > 0 or rental["state"] != "running" or view["step"] in ("download", "cache", "after"):
            return
        if rec is not None:
            if rec.get("state") == "running":
                if not (self.job.work / HOURS).exists() or (jc.read_json(self.job.work / HOURS) or {}).get("key") != key:
                    jc.write_json(self.job.work / HOURS, {"key": key})
                    self.job.note("The approved hours are over: the training is ended and its saves are used.", "warning")
                self.stop_run(rec)
            return
        self.r.finish(key, "stop", END_WAIT, "Stopping the rented machine")
        self.job.long.ended()
        raise rj.JobError("over-limit", "The approved hours were over before the training had started on the rented machine.")

    def may_hold(self, key: str, view: dict, rec: dict | None) -> bool:
        """The machine can be left running for the runner: that was approved, its run is over, everything was fetched, its
        approved hours are not over, and nothing ends it."""
        r = self.r
        return self.approval["then"] == "hold" and view["state"] == "done" and rec is not None and \
            rec.get("state") in ("done", "ended") and not rec.get("pull_error") and \
            (r.sync(key) or {}).get("state") == "running" and self.in_hours(r.known(key)) and r.ending(key) is None and r.held(key)

    def in_hours(self, rental: dict) -> bool:
        return (self.r.seconds_left(rental) or 0) > 0

    def over(self, key: str, view: dict, rec: dict | None) -> dict | None:
        """The send has ended: its saves, then what the approval says about the machine."""
        return self.guarded(key, lambda: self.result(key, view, rec))

    def guarded(self, key: str, work):
        """work(), once the run of this key is over or is being ended. While a training runs, an error of this command leaves
        it running: it goes on and a Resume follows it. A machine that nothing uses any more must not outlive an error."""
        try:
            return work()
        except rj.Stopped:
            raise
        except (Exception, SystemExit) as e:
            rental = self.r.sync(key)
            if rental["state"] in jr.SETTLED or rental.get("held") or (
                    isinstance(e, rj.JobError) and e.code in ("rental-left", "rental-unclear", "busy")):
                raise
            jr.log(f"{type(e).__name__}: {e}")
            self.r.finish(key, "stop", AFTER_WAIT, "Stopping the rented machine")
            self.job.long.ended()
            raise

    def result(self, key: str, view: dict, rec: dict | None) -> dict | None:
        job, r, then = self.job, self.r, self.approval["then"]
        back = self.came_back(key, r.ending(key))
        if back:  # (a command that was killed while the user's new start was used: the files first, whatever the run was)
            self.bring_home(key)
            rec = r.run(view)
        folder = self.folder(key)
        if folder is not None and self.cut_short(folder, jt.read_status(folder)):
            # (a Stop that was itself ended by force: a training that was cut short is no result)
            if r.ending(key) is None:
                self.fetch_state(key, view)
            self.wind_up(key)
            job.long.ended()
            return None
        if not back and view["state"] == "done" and then == "hold":
            rec = self.fetch_rest(key, view, rec)
        st = jt.read_status(folder) if folder is not None else {}
        found = self.found(key)
        # (the send may have failed after a run that finished, when the machine reached its limit: what is here counts)
        good = bool(found) and (view["state"] == "done" or not self.lost(key)[0]) and (
            jt.finished(st) or bool(rec and rec.get("state") == "done" and not st.get("error")))
        summary = self.take(key, folder, st, found) if good else None  # (first here, whatever becomes of the machine)
        if good and not self.lost(key)[0] and self.may_hold(key, view, rec):
            job.rental(key, held=True)
            job.long.ended()
            return summary
        e = self.wind_up(key) if then == "hold" else r.settle(key, AFTER_WAIT, "Ending the rented machine")
        job.long.ended()
        if not good:
            r.tell(e, key)
            error = st.get("error") or (rec or {}).get("error")
            if error:
                raise rj.JobError("failed", jt.failed_because(error))
            if view["state"] == "done" and rec and rec.get("state") == "done":
                self.all_here(key, e, rec, [])
            why = str(view["error"] or view["result"] or "it ended without saying why").replace(" Its machine is being ended.", "")
            if rec and rec.get("state") in ("running", "lost") and r.known(key)["state"] == "stopped":
                # it was last seen training: this PC was off, or the machine out of reach, until it had stopped itself
                raise rj.JobError("files-missing", f"{why.rstrip('.')}. What the training saved there after this PC last saw it "
                                                   f"is only on the stopped machine. {r.price_text(key)} {r.how(RUN_AGAIN)}")
            raise rj.JobError("failed", f"The training on the rented machine failed: {why}", retry=True)
        self.all_here(key, e, rec, found)
        if e.get("error") == "files-missing":
            self.r.files_missing(key, e, RUN_AGAIN)
        if e.get("error"):
            job.note(f"{e['text']} {r.price_text(key)}", "warning")
        if then == "hold":
            job.note(NOT_HELD, "warning")
        return summary

    def fetch_rest(self, key: str, view: dict, rec: dict | None, every: bool = False) -> dict | None:
        """The machine still runs: a last download that failed or left a save out is tried again. `every`: any other file as
        well."""
        r, most = self.r, jr.WORK_WAIT
        left = r.seconds_left(r.known(key))
        if left is not None and not (every and left <= -jr.LATE):  # (one that runs again long after its hours has its own time)
            most = min(most, left + jr.LATE)

        def lacking(_) -> bool:
            saves, others = self.lost(key)
            return bool((r.run(view) or {}).get("pull_error") or saves or (every and others))
        self.downloads(key, view, [k for k in r.v.fleet.DOWNLOAD_KINDS if k != "states"], most, lacking)
        return r.run(view)

    def downloads(self, key: str, view: dict, kinds: list[str], most: float, lacking) -> None:
        """Downloads by the app until lacking(one of them went well) says no: PULL_TRIES at most, in `most` seconds. One that
        goes already (the Fleet begins its own when it sees that a run is over; a command that was killed left one behind)
        is waited for and is no try: the files are looked at after it, and no machine is stopped under it."""
        job, r, until, tries, got = self.job, self.r, jr.clock() + most, 0, False
        while True:
            rec, left = r.run(view), until - jr.clock()
            if rec is None or left <= 0 or r.sync(key)["state"] in jr.SETTLED:
                break
            went = None
            if not r.fleet.downloading(rec["key"]):
                if tries >= PULL_TRIES or not lacking(got):
                    break
                went = self.pull(rec, kinds, left)
            if went is None:
                job.progress("Fetching the files of the training again")
                r.beat()
            else:
                tries, got = tries + 1, got or went
            if not went:
                jr.pause(job, jr.BEAT)

    def pull(self, rec: dict, kinds: list[str], most: float) -> bool | None:
        """One download by the app, for `most` seconds at the longest: whether it went well. None: it has to wait for another."""
        r = self.r
        try:
            error = r.within(most, lambda: r.fleet.pull_now(rec["key"], kinds), "Fetching the files of the training again",
                             r.beat).get("error")
        except (rj.JobError, rj.Stopped):
            raise
        except (Exception, SystemExit) as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        if error:
            jr.log(error)
        return None if any(x in str(error) for x in GOING) else not error

    def take(self, key: str, folder: Path | None, st: dict, found: list) -> dict:
        """The saves and the settings into --out. The settings are the ones with this PC's paths: those in the run's own
        folder name the machine's folders, and a test on this PC could not use them."""
        if folder is not None:
            self.how_it_ended(folder, st)
        path = self.job.out / ".work" / CONFIG
        if not path.is_file():
            self.config(self.s["name"]).save(self.job.work / CONFIG)
        return self.place_saves(found, path)

    def how_it_ended(self, run_dir: Path, st: dict) -> None:
        if (jc.read_json(self.job.out / ".work" / HOURS) or {}).get("key") != self.job.long.key:
            super().how_it_ended(run_dir, st)
        elif not jt.complete(st):
            self.job.note(f"The approved hours were over at step {int(st.get('step') or 0)} of {int(st.get('total') or 0)}; "
                          "the saves up to there are used.", "warning")

    # -- the end

    def end(self) -> None:
        """Stop: the run saves and ends, its files come here, the machine is stopped, deleted when that was approved, or left
        running as held for the runner's rental-end. job.json is `ended` only once that is certain; else rental-left or rental-unclear."""
        job, r = self.job, self.r
        key = job.long.key
        rental = r.known(key) and r.sync(key)
        jr.stopped_at(job)
        try:
            if rental is None:
                self.call_off(key)
            elif rental["state"] not in jr.SETTLED:
                if r.surely(key) is None:
                    r.adrift(key)
                else:
                    self.end_send(key)
            job.long.ended()
        finally:  # (also when the machine could not be ended: what is here is here)
            try:
                folder = self.folder(key)
            except (Exception, SystemExit) as e:  # noqa: BLE001  (the error on its way says more)
                jr.log(f"{type(e).__name__}: {e}")
                folder = None
            if folder is not None:
                self.keep_so_far(folder, lambda: self.found(key))

    def end_send(self, key: str) -> None:
        """The run first: it is stopped over ssh, which needs no lock, so it saves also while another program runs the sends.
        Then the machine. A stopped machine can never be compared with this PC, so it could never be deleted: when a `hold`
        was approved and everything of the run came here, it stays on, held, and the runner's rental-end follows at once; a
        `delete` is done here (Rentals.finish_stop)."""
        job, r, began, saved, waited = self.job, self.r, jr.clock(), None, True
        while True:
            try:
                r.beat()
            except rj.JobError as e:  # (an older program runs the sends)
                jr.log(e)
            rental, view = r.sync(key), r.surely(key)
            rec = r.run(view)
            try:
                self.remember(key, rec)
            except OSError as e:
                jr.log(f"{type(e).__name__}: {e}")
            if rental["state"] not in jr.SETTLED:  # (as soon as the run is over: the app may stop the machine at its next step)
                self.note_state(key, rec)
            t = jr.clock()
            if view is None or view["state"] in r.v.send.FINAL or rec is None or r.ending(key) is not None or \
                    rental["state"] in jr.SETTLED:
                break  # (nothing of it trains there, or everything of it is here)
            if rec.get("state") == "running" and not (r.m.holder is None and r.run_over(rec)):
                if t - began >= SAVE_WAIT:
                    waited = False
                    break
                if self.stopped_marker(key) is None:
                    self.mark_stop(int(rec.get("step") or 0) if jt.training({"stage": rec.get("stage")}) else 0)
                self.stop_run(rec)
                job.progress("Stopping the training on the rented machine")
            else:
                saved = t if saved is None else saved
                if t - saved >= FETCH_WAIT:
                    waited = False
                    break
                job.progress("Fetching the files of the training")
            jr.pause(job, jr.BEAT)
        if view is not None and job.stopping and jr.runner_here(job) and self.may_hold(key, view, rec):
            job.rental(key, held=True)
            return
        # (no run was started yet: the app's own proof says whether anything is there)
        fetched = waited and (rec is None or rec.get("state") not in ("running", "lost") and not rec.get("pull_error"))
        r.finish_stop(key, self.approval["then"], fetched, END_WAIT)
