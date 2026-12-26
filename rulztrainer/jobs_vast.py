"""`train` on a rented vast.ai machine (docs/workflow-steps.md in the suite repository, "On a rented machine"; the rules
are docs/job-contract.md's "Long jobs" and "Rentals").

The settings, the checks and the result are jobs_train's; the machine is jobs_rent's. One start key is one rent and one
send of the app (rulz_send.rent_and_send): a command that finds its key follows that send, whoever runs it, and never
rents under it again. What a key's job.json says decides how a command that comes later goes on:

| job.json | The rental in it | Then |
| --- | --- | --- |
| open | none | Killed before the rent was recorded, so it was not sent: called off, and a new job |
| open | any | The send of the key is followed to its end |
| ended | held | The training is over: its saves again, then done |
| ended | settled, and the run had finished | The same. Files that are not here: files-missing |
| ended | settled, and the run failed or was stopped | A new job with a new key, from the newest state on this PC |

The training ends when the approved hours are over (Rentals.seconds_left), half an hour before the machine's own timer:
time for its last save and the downloads."""
from __future__ import annotations

import math
import time
from pathlib import Path

from . import jobs_common as jc
from . import jobs_rent as jr
from . import jobs_train as jt
from . import rulz_job as rj

RUNS = "rented.json"  # in .work: {"runs": [{"key", "folder", "from"}]}, the runs of this step's rentals, oldest first
CONFIG = "config.yaml"  # in .work: the settings with this PC's paths, as the test on either place needs them
HOURS = "hours.json"  # in .work: {"key"}, the approved hours ended this key's training
LOOK = 60.0  # seconds between two searches for an offer
STOP_AGAIN = 120.0  # seconds between two Stops sent to a run
SAVE_WAIT = 480.0  # seconds a training gets after a Stop to save and end
FETCH_WAIT = 420.0  # and then its files to arrive
END_WAIT = 540.0  # and then the machine to stop: together under the runner's half hour
AFTER_WAIT = 5400.0  # seconds an ending the approval asked for may take: the proof alone may take 40 minutes
PULL_TRIES = 3
SLOW = 10.0  # seconds the first question to vast.ai may take in `check` before the second is left out
SETUP_GB = 5.0  # what the machine downloads to install the Trainer itself
NO_FOLDER = "The folder the Trainer downloads runs to is not there. Connect its drive, or choose another one in the Fleet tab."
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
    plan = v.plan.plan_send(config, jc.ROOT, gpus=1, links={})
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


# ---- the step ---------------------------------------------------------------------------------------------------------


class Rented(jt.Train):
    files_here = False

    def __init__(self, job: rj.Job):
        super().__init__(job)
        self.approval = job.request["where"]["rental"]
        self.r = jr.rentals(job)
        self._stop_sent = -1e18
        self.why = "The machine that fitted was not there any more"  # why the last rent did not happen

    # -- the runs of this step's rentals

    def runs(self) -> list[dict]:
        data = jc.read_json(self.job.out / ".work" / RUNS) or {}
        return [r for r in data.get("runs") or [] if isinstance(r, dict) and r.get("folder")]

    def remember(self, key: str, rec: dict | None) -> None:
        """Where the files of this key's run arrive on this PC, kept even when the app forgets the send."""
        if rec is None:
            return
        folder, runs = str(self.r.fleet.pull_folder(rec)), self.runs()
        mine = {"key": key, "folder": folder, "from": self.job.long.app.get("from")}
        if mine not in runs:
            jc.write_json(self.job.work / RUNS, {"runs": [r for r in runs if r["key"] != key] + [mine]})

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

    def carry(self) -> Path | None:
        """The newest whole training state of this step's earlier rentals on this PC."""
        for r in reversed(self.runs()):
            state = jt.newest_state(Path(r["folder"]))
            if state is not None:
                return state
        return None

    # -- the run

    def run(self) -> dict:
        long = self.job.long
        key = long.key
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
        if r.send(key) is None:
            return
        r.ask_end(key, "stop")
        while True:
            r.push(key)
            i = r.intent(key)
            if i is not None and i["state"] == "unresolved":
                try:
                    r.market.dismiss_intent(i["label"])
                except r.v.market.MarketError as e:
                    jr.log(e.message)
            elif i is None:
                got = r.record(key)
                if got is None or got["state"] == "none":
                    return
                if got["instance"] is not None:
                    r.sync(key)
                    r.settle(key, END_WAIT, "Stopping the rented machine", stopping=True)
                    return
            self.job.progress("Making sure that no machine was rented")
            jr.pause(self.job, jr.BEAT)

    def again(self, key: str) -> dict | None:
        """An ended job of this step: its result when its run finished, None when a new job goes on."""
        r = self.r
        rental = r.known(key)
        if rental is None or rental["state"] == "none":
            return None
        config = self.job.out / "config.yaml"
        if not self.runs() and self.job.finished and config.is_file():
            # .work is removed only once result.json was written: this step was done, and its files are all here
            return {"best": "best" if "best" in self.job.finished else None,
                    "config": {"file": "config.yaml", "sha256": rj._hash(config)}}
        folder = self.folder(key)
        st = jt.read_status(folder) if folder is not None else {}
        rec = r.run(r.send(key))
        finished = jt.finished(st) or bool(rec and rec.get("state") == "done")
        found = self.found(key)
        if rental.get("held"):
            if not found:
                raise rj.JobError("failed", "The training is over and its machine is held, but its saves are not on this PC.")
            return self.take(key, folder, st, found)
        if not finished or (folder is not None and self.cut_short(folder, st)):
            return None
        e = r.ending(key) or {}
        lost = [m["path"] for m in e.get("missing") or [] if m["path"].endswith(".safetensors") and "/state_" not in m["path"]]
        if not found or lost:
            self.r.files_missing(key, e)
        r.tell(e)
        return self.take(key, folder, st, found)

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
        plan = v.plan.plan_send(config, jc.ROOT, gpus=1, links=links)
        need = sizes(cfg, plan, len(job.source.items))
        for code, message in reasons(plan) + upload_names(v, plan) + room_problem(need, self.approval["diskGb"]):
            raise rj.JobError(code, message)
        for text in plan.notes:
            job.note(text, "info")
        self.came_from = int(state.name[6:]) if state is not None else None
        return cfg, config, plan, need

    def limits(self, need: dict, key: str | None = None) -> dict:
        try:
            return self.r.v.market.approval_limits(self.approval, need["send"] + need["fetch"], need["back"], key)
        except self.r.v.market.MarketError as e:
            raise rj.JobError("bad-request", e.message) from None

    def no_offer(self, why: str):
        hours = self.approval["lookHours"]
        raise rj.JobError("no-offer", f"No machine within the approval could be rented{f' in {hours:g} hours' if hours else ''}. "
                                      f"{why.rstrip('.')}.", retry=True)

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
            try:
                got = r.market.choose(self.limits(need))
            except r.v.market.MarketError as e:
                why = self.refused(e)
            else:
                if got["offer"] is not None:
                    return got["offer"]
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
        key = long.ask(job=cfg.job_name, **({} if self.came_from is None else {"from": self.came_from}))

        def asked(record: dict) -> None:
            job.check_stop()
            job.rental(key, **{**{k: record[k] for k in jr.FIELDS}, "gpu": (str(record["gpu"]).strip() or "GPU")[:60]})

        def not_rented() -> None:
            if r.known(key) is not None:
                job.rental(key, state="none")
            long.ended()
        job.progress("Renting a machine")
        try:
            r.m.rent_and_send(cfg.job_name, config, jc.ROOT, offer=offer, limits=self.limits(need, key),
                              then=self.approval["then"], on_asked=asked, choices=choices(plan), links=plan.links)
        except MarketError as e:
            jr.log(f"{e.kind}: {e.message}")
            if not e.definite:
                return key  # (it may have been rented: the follower finds out)
            not_rented()
            job.check_stop()
            if e.kind == "aborted":
                raise rj.JobError("failed", "The rental could not be written down, so nothing was rented.") from None
            self.why = self.refused(e)
            job.note(f"Nothing was rented: {self.why}", "info")
            return None
        except SendError as e:  # (before anything was rented)
            not_rented()
            busy = isinstance(e, r.v.send.SendBusy) or "already being sent" in str(e)
            raise rj.JobError("busy" if busy else "failed", str(e), retry=busy) from None
        except Exception as e:
            if r.known(key) is None:  # (the rent goes out after the record: nothing was sent)
                long.ended()
                raise
            jr.log(f"{type(e).__name__}: {e}")  # (the follower finds out what became of it)
        return key

    # -- following it

    def follow(self, key: str) -> dict | None:
        """Follows the send of a key to its end; answers the summary, or None when no machine was rented under it (the job
        is ended then). Stopped passes."""
        job, r = self.job, self.r
        while True:
            job.check_stop()
            r.beat()
            rental, view = r.sync(key), r.send(key)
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
                if view["state"] in r.v.send.FINAL:
                    return self.over(key, view, rec)
                self.hours(key, rental, view, rec)
                self.say(view, rec)
            jr.pause(job, jr.BEAT)

    def say(self, view: dict, rec: dict | None) -> None:
        job = self.job
        if view["step"] == "run" and rec and rec.get("state") == "running" and rec.get("total") and not str(
                rec.get("stage") or "").startswith("caching"):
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
            self.r.fleet.stop_run(rec["job"])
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
        self.r.ask_end(key, "stop")
        self.r.settle(key, END_WAIT, "Stopping the rented machine")
        self.job.long.ended()
        raise rj.JobError("over-limit", "The approved hours were over before the training had started on the rented machine.")

    def over(self, key: str, view: dict, rec: dict | None) -> dict:
        """The send has ended: its saves, then what the approval says about the machine."""
        job, r, then = self.job, self.r, self.approval["then"]
        folder = self.folder(key)
        rec = self.fetch_rest(view, rec)
        st = jt.read_status(folder) if folder is not None else {}
        found = self.found(key)
        good = view["state"] == "done" and bool(found) and (
            jt.finished(st) or bool(rec and rec.get("state") == "done" and not st.get("error")))
        if good and then == "hold" and not (rec and rec.get("pull_error")):
            summary = self.take(key, folder, st, found)
            if (r.sync(key) or {}).get("state") == "running" and r.ending(key) is None:
                job.rental(key, held=True)
            else:
                r.settle(key, AFTER_WAIT, "The rented machine is ending")
                job.note("The machine of the training is not running any more, so it cannot be used for the next step.",
                         "warning")
            job.long.ended()
            return summary
        summary = self.take(key, folder, st, found) if good else None  # (first here, whatever becomes of the machine)
        if then == "hold" and r.ending(key) is None:
            r.ask_end(key, "stop")
        e = r.settle(key, AFTER_WAIT, "Ending the rented machine")
        r.tell(e)
        job.long.ended()
        if not good:
            error = st.get("error") or (rec or {}).get("error")
            if error:
                raise rj.JobError("failed", jt.failed_because(error))
            if view["state"] == "done" and rec and rec.get("state") == "done":
                self.r.files_missing(key, e)
            why = str(view["error"] or view["result"] or "it ended without saying why").replace(" Its machine is being ended.", "")
            if rec and rec.get("state") in ("running", "lost") and r.known(key)["state"] == "stopped":
                # it was last seen training: this PC was off, or the machine out of reach, until it had stopped itself
                raise rj.JobError("files-missing", f"{why.rstrip('.')}. What the training saved there after this PC last saw it "
                                                   f"is only on the stopped machine. {r.price_text(key)}")
            raise rj.JobError("failed", f"The training on the rented machine failed: {why}", retry=True)
        if e.get("error") == "files-missing" or (then == "hold" and rec and rec.get("pull_error")):
            self.r.files_missing(key, e)
        if e.get("error"):
            job.note(f"{e['text']} {r.price_text(key)}", "warning")
        return summary

    def fetch_rest(self, view: dict, rec: dict | None) -> dict | None:
        """A held machine still runs: a last download that failed is tried again."""
        r = self.r
        for _ in range(PULL_TRIES if view["state"] == "done" and self.approval["then"] == "hold" else 0):
            if rec is None or not rec.get("pull_error"):
                break
            self.job.progress("Fetching the files of the training again")
            try:
                r.fleet.pull_now(rec["key"], [k for k in r.v.fleet.DOWNLOAD_KINDS if k != "states"])
            except (Exception, SystemExit) as e:  # noqa: BLE001
                jr.log(f"{type(e).__name__}: {e}")
                jr.pause(self.job, jr.BEAT)
            rec = r.run(view)
        return rec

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
        """Stop: the run saves and ends, its files come here, the machine is stopped. job.json is `ended` only once
        vast.ai says so; else rental-left or rental-unclear."""
        job, r = self.job, self.r
        key = job.long.key
        rental = r.known(key)
        if rental is None:
            self.call_off(key)
        elif rental["state"] not in jr.SETTLED:
            if r.send(key) is None:
                r.adrift(key)
            else:
                self.end_send(key)
        job.long.ended()

    def end_send(self, key: str) -> None:
        r, began, saved = self.r, jr.clock(), None
        while True:
            r.push(key)
            r.sync(key)
            view = r.send(key)
            rec = r.run(view)
            self.remember(key, rec)
            t = jr.clock()
            if view is None or view["state"] in r.v.send.FINAL or rec is None or r.ending(key) is not None:
                break  # (nothing of it trains there, or everything of it is here)
            if rec.get("state") == "running":
                if t - began >= SAVE_WAIT:
                    break
                if self.stopped_marker(key) is None:
                    self.mark_stop(int(rec.get("step") or 0) if jt.training({"stage": rec.get("stage")}) else 0)
                self.stop_run(rec)
                self.job.progress("Stopping the training on the rented machine")
            else:
                saved = t if saved is None else saved
                if t - saved >= FETCH_WAIT:
                    break
                self.job.progress("Fetching the files of the training")
            jr.pause(self.job, jr.BEAT)
        try:
            r.ask_end(key, "stop")
        except rj.JobError:  # (an older program runs the sends: settle stops the machine itself)
            r.stop_here(key)
        r.settle(key, END_WAIT, "Stopping the rented machine", stopping=True)
