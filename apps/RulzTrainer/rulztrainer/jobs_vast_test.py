"""`lora-test` on the rented machine that the training before it holds (docs/workflow-steps.md in the suite repository, "On
a rented machine"). The prompts, the spec, the items and the summary are jobs_test's; the machine is jobs_rent's.

Nothing is rented and no limit is asked again: the machine was counted in full when it was rented, and its timer is
never moved. So a test that does not fit the time left is refused before the machine is touched. From the moment this
command's job.json lists the rental (under the key of the training that rented it) the machine is this step's: whatever
happens then, the command ends it as the approval says, and only then its job is `ended`.

The test runs on the machine by the agent's test-start, under an id this command writes into job.json first, with
--keep-done: a start whose answer was lost, and a Resume, are the same test, and what it finished is kept. The id is
also given to the app (SendManager.add_test) before the start: its files then have to be here before a delete."""
from __future__ import annotations

import json
import secrets
import shlex
from datetime import datetime, timezone
from pathlib import Path

from . import jobs_common as jc
from . import jobs_rent as jr
from . import jobs_test as jl
from . import rulz_job as rj

START_TIME, PICTURE_TIME = 180.0, 5.0  # seconds a test needs at the very least: to load the model, and for a picture
ALIVE = 60.0  # seconds between two words to the machine's idle watchdog
SILENT = 900.0  # seconds the machine may not answer before the test counts as lost
STOP_WAIT = 300.0  # seconds a test gets after a Stop to finish its picture
END_WAIT = 540.0  # as jobs_vast's
AFTER_WAIT = 5400.0  # as jobs_vast's
REFUSALS = 10  # times in a row the machine may refuse to start the test (an earlier start may still hold its lock)
CLOSE_TRIES = 5  # an ending that meets an error of this PC is tried again so often, before vast.ai itself is told to stop
GOING = ("queued", "loading", "rendering", "scoring", "done")  # nothing has to be started
FINAL = ("done", "stopped", "failed", "refused")
FETCHING = "Fetching the test pictures"
GONE = "The machine of the training is not there for this test any more. Make the training again, or test on this PC."


class Unanswered(Exception):
    """The machine did not answer, or not as it should: asked again."""


def picture_count(request: dict, source) -> int:
    s = request["settings"]
    prompts, seeds = jl.prompts_of(s["prompts"]["value"])
    return (len(source.items) * len(s["strengths"]) + 1) * len(prompts) * len(seeds)


def check(request: dict, source) -> rj.Check:
    s, use = request["settings"], request["where"]["rental"]["use"]
    out = jl.check(request, source)
    if out.problems:
        return out
    photos = jl.pictures(s["references"])
    size = sum(Path(p).stat().st_size for p in photos)
    if photos:
        rj._say("note", level="info", message=f"Leaves this PC for the rented machine: {len(photos)} reference "
                                              f"photo{'' if len(photos) == 1 else 's'}, {jr.size_text(size)}, and the test "
                                              "prompts.")
    else:
        rj._say("note", level="info", message="Leaves this PC for the rented machine: the test prompts. There are no "
                                              "reference photos.")
    if use == "later":
        return out
    from .jobs_vast import account_problems

    v = jr.modules()
    out.problems += account_problems(v)
    try:
        rental = jr.build(v).rental(use)
    except (Exception, SystemExit) as e:  # noqa: BLE001 - (it is looked at again when the step runs)
        jr.log(f"{type(e).__name__}: {e}")
        return out
    if rental is None or rental["state"] != "running":
        out.problems.append(("job-lost", GONE))
    else:
        if source is not None and rental["timerEndsAt"]:
            out.problems += too_long(rental, picture_count(request, source))
        if not rental["held"] and not out.problems:
            out.problems.append(("job-lost", GONE))
    return out


def too_long(rental: dict, count: int) -> list[tuple[str, str]]:
    left = rental["timerEndsAt"] / 1000 - jr.RESERVE - jr.now()
    need = START_TIME + PICTURE_TIME * count
    if left >= need:
        return []
    return [("over-limit", f"The rented machine has {max(0, int(left // 60))} minutes of its approved hours left, and "
                           f"{count} test pictures take at least {int(need // 60) + 1}.")]


class RentedTest(jl.Test):
    def __init__(self, job: rj.Job):
        super().__init__(job)
        self.r = jr.rentals(job)
        rental = job.request["where"]["rental"]
        self.use, self.then = rental["use"], rental["then"]
        self._told = self._heard = -1e18
        self._over = False  # the approved hours ended the test
        self._late = False  # its results are being fetched, for which there is time after the hours

    # -- the machine

    def target(self):
        return self.r.target(self.r.known(self.use)["instance"])

    def ask(self, *args: str, config: bytes | None = None, retry: bool = True, right=lambda answer: True) -> dict:
        """One command of the agent on the machine; its JSON answer, an object that `right` says yes to. Unanswered when
        there is none or it makes no sense (that does not count as heard), JobError when the agent refuses."""
        remote = self.r.v.remote
        try:
            done = self.target().agent(*args, config=config, retry=retry, timeout=180)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            raise Unanswered(f"{type(e).__name__}: {e}") from None
        said = (done.stderr or b"").decode("utf-8", "replace").strip()
        if done.returncode in (remote.SSH_FAILED, remote.TIMED_OUT):
            raise Unanswered(said or "no answer")
        if done.returncode != 0:
            self._heard = jr.clock()
            jr.log(f"{args[0]}: {said}")
            raise rj.JobError("failed", "The rented machine refused a step of the LoRA test; its reason is in the log.",
                              retry=True)
        try:
            answer = json.loads(done.stdout)
        except (ValueError, TypeError, RecursionError):
            raise Unanswered(f"{args[0]}: its answer could not be read") from None
        if not isinstance(answer, dict) or not right(answer):
            raise Unanswered(f"{args[0]}: its answer makes no sense")
        self._heard = jr.clock()
        return answer

    def alive(self) -> None:
        """Tells the machine's idle watchdog that somebody works there: sending and fetching use no graphics card."""
        if jr.clock() - self._told < ALIVE:
            return
        self._told = jr.clock()
        try:
            self.ask("watchdog", "alive")
        except (Unanswered, rj.JobError) as e:
            jr.log(e)

    def step(self, text: str | None = None) -> dict:
        """One look: the app's own work, the rental, the watchdog. JobError when the machine is not running any more."""
        self.job.check_stop()
        self.r.beat()
        rental = self.r.sync(self.use)
        if rental["state"] != "running":
            raise rj.JobError("job-lost", "The rented machine ended before the LoRA test was done.")
        self.in_time(rental)
        self.alive()
        if text:
            self.job.progress(text)
        return rental

    def in_time(self, rental: dict) -> None:
        """The approved hours count for all of it, sending and starting too; only the results may be fetched after them."""
        left = self.r.seconds_left(rental)
        if left is not None and left <= (-jr.LATE if self._late else 0):
            self._over = True
            raise rj.JobError("over-limit", "The approved hours of the rented machine were over before the LoRA test was done.")

    def again(self, what, text: str):
        """what(), asked again while the machine does not answer; job-lost after SILENT seconds of that."""
        self._heard = began = jr.clock()
        while True:
            self.step(text)
            try:
                return what()
            except Unanswered as e:
                jr.log(e)
                self.quiet()
                if jr.clock() - began >= jr.WORK_WAIT:
                    raise rj.JobError("failed", "The LoRA test on the rented machine could not go on; the log says why.",
                                      retry=True) from None
                jr.pause(self.job, jr.BEAT)

    def quiet(self) -> None:
        if jr.clock() - self._heard >= SILENT:
            raise rj.JobError("job-lost", f"The rented machine did not answer for {int(SILENT // 60)} minutes.")

    # -- the test there

    def named(self) -> tuple[str, Path]:
        """The id of this step's test and the folder of its files on this PC, which take_over wrote into job.json before
        anything of it existed. The files lie where the proof before a delete looks for them."""
        app = self.job.long.app
        return app["test"], Path(app["folder"])

    def complete(self, folder: Path) -> bool:
        return bool((jc.read_json(folder / "results.json") or {}).get("complete"))

    def there(self, job_name: str) -> set[str]:
        """The files of the training on the machine that are what this step was given, by SHA-256; config.yaml when there
        is one."""
        want = {item.file: item.sha256 for item in self.job.source.items}
        names = " ".join(shlex.quote(n) for n in [*want, "config.yaml"])
        folder = shlex.quote(f"output/{job_name}")
        try:
            done = self.target().run(f"cd {folder} && sha256sum -- {names}", timeout=600)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            raise Unanswered(f"{type(e).__name__}: {e}") from None
        if done.returncode in (self.r.v.remote.SSH_FAILED, self.r.v.remote.TIMED_OUT):
            raise Unanswered("no answer")
        self._heard = jr.clock()
        got = set()
        for line in (done.stdout or b"").decode("utf-8", "replace").splitlines():
            digest, _, name = line.strip().partition("  ")
            if name == "config.yaml" or want.get(name) == digest:
                got.add(name)
        return got

    def copy(self, most: float, work, text: str, look=None) -> None:
        """work(), files that go there or come here, for `most` seconds at the longest. Unanswered when it failed."""
        def tried() -> None:
            try:
                work()
            except (Exception, SystemExit) as e:  # noqa: BLE001
                raise Unanswered(f"{type(e).__name__}: {e}") from None
        try:
            self.r.within(most, tried, text, look)
        except jr.Overdue as e:
            raise Unanswered(e) from None

    def upload(self, files: list[tuple[Path, str]], folder: str, text: str) -> None:
        target = self.target()
        self.copy(jr.WORK_WAIT, lambda: self.r.fleet.send(target, files, folder, hidden=False), text, self.step)
        self._heard = jr.clock()

    def remote_spec(self, test_id: str) -> dict:
        """The spec of this test with the machine's paths, everything it names being there. The saves and the settings
        are the ones the training left there; a save that is not there (from an earlier machine) is sent, and so are the
        reference photos, both outside output/."""
        spec = self.spec(test_id)  # (this PC's paths; checks every save's SHA-256)
        view = self.r.send(self.use)
        if view is None:
            raise rj.JobError("job-lost", GONE)
        job_name, ours = view["job"], f"datasets/_workflow_{test_id}"
        have = self.again(lambda: self.there(job_name), "Preparing the LoRA test on the rented machine")
        if "config.yaml" not in have:
            raise rj.JobError("job-lost", "The training's folder is not on the rented machine any more.")
        send = []
        for c, item in zip(spec["contestants"], self.job.source.items):
            c["config"] = f"output/{job_name}/config.yaml"
            if item.file in have:
                c["lora"] = f"output/{job_name}/{item.file}"
            else:
                send.append((self.job.source.path(item), item.file))
                c["lora"] = f"{ours}/{item.file}"
        photos = spec["scoring"]["face_refs"]
        names = [f"ref_{n + 1:03d}{Path(p).suffix.lower()}" for n, p in enumerate(photos)]
        send += [(Path(p), name) for p, name in zip(photos, names)]
        if send:
            text = "Sending the reference photos to the rented machine"
            self.again(lambda: self.upload(send, ours, text), text)
        refs = [f"{ours}/{name}" for name in names]
        spec["scoring"].update(face_refs=refs, body_refs=list(refs))
        return spec

    def status(self, test_id: str) -> dict | None:
        """The test's state on the machine; None when there is no such test."""
        def right(answer: dict) -> bool:
            tests = answer.get("tests")
            return isinstance(tests, list) and all(isinstance(t, dict) for t in tests) and all(
                isinstance(t.get("state"), str) and all(isinstance(t.get(k), (int, float, type(None)))
                                                        for k in ("done", "total", "eta_s"))
                for t in tests if t.get("test_id") == test_id) and all("test_id" in t for t in tests)
        return next((t for t in self.ask("test-status", right=right)["tests"] if t["test_id"] == test_id), None)

    def begin(self, test_id: str) -> None:
        st = self.again(lambda: self.status(test_id), "Preparing the LoRA test on the rented machine")
        if st is not None and st.get("state") in GOING:
            return  # (an earlier start of this step did it)
        spec = json.dumps(self.remote_spec(test_id)).encode("utf-8")
        try:
            self.r.m.add_test(self.use, test_id)  # (before the start: a test nobody named blocks the delete)
        except self.r.v.send.SendBusy:
            raise rj.JobError("busy", jr.OLD_HOLDER, retry=True) from None
        except self.r.v.send.SendError as e:  # (its hour limit is used up, or the app knows it no more)
            jr.log(e)
            raise rj.JobError("job-lost", GONE) from None
        refused = 0

        def start() -> None:
            nonlocal refused
            st = self.status(test_id)  # (first: the answer of an earlier try may have been lost)
            if st is not None and st.get("state") in GOING:
                return
            self.in_time(self.r.known(self.use))
            try:
                self.ask("test-start", "--keep-done", config=spec, retry=False)
            except rj.JobError as e:
                refused += 1
                if refused >= REFUSALS:
                    raise
                raise Unanswered(e.message) from None
        self.again(start, "Starting the LoRA test on the rented machine")

    def follow(self, test_id: str) -> dict:
        """The test's last state. The approved hours end it like a Stop."""
        self._heard = seen = jr.clock()
        while True:
            try:
                self.step()
            except rj.JobError as e:
                if e.code != "over-limit":
                    raise
                self.halt(test_id, STOP_WAIT)
                try:
                    return self.status(test_id) or {}
                except (Unanswered, rj.JobError) as e2:
                    jr.log(e2)
                    return {}
            try:
                st = self.status(test_id) or {}
            except Unanswered as e:
                jr.log(e)
                self.quiet()
                st = {}
            state = st.get("state")
            if state in FINAL:
                return st
            seen = jr.clock() if state else seen
            if jr.clock() - seen >= SILENT:
                raise rj.JobError("job-lost", "The rented machine does not know the LoRA test any more.")
            if state == "rendering" and st.get("total"):
                eta = st.get("eta_s")
                self.job.progress(f"Testing on the rented machine: {st.get('current') or 'rendering'}",
                                  done=int(st.get("done") or 0), total=int(st["total"]),
                                  seconds_left=eta if isinstance(eta, (int, float)) else None)
            else:
                self.job.progress("Testing on the rented machine: " + (
                    "scoring the pictures" if state == "scoring" else "loading the model"))
            jr.pause(self.job, jr.BEAT)

    def halt(self, test_id: str, most: float) -> bool:
        """Ends the test on the machine: it finishes the picture in hand and writes what it has. Whether it is over."""
        began, asked = jr.clock(), False
        while jr.clock() - began < most:
            try:
                st = self.status(test_id)
                if st is None or st.get("state") in FINAL:
                    return True
                if not asked:
                    self.ask("test-stop", test_id)
                    asked = True
            except (Unanswered, rj.JobError) as e:
                jr.log(e)
            self.job.progress("Stopping the LoRA test on the rented machine")
            jr.pause(self.job, jr.BEAT)
        return False

    def fetch(self, test_id: str, folder: Path, until: float | None = None) -> None:
        """Every file of the test into its folder on this PC. `until` (jr.clock): after a Stop, the end of the time for it.
        Else the copy has half an hour, and step() goes on beside it: the approved hours, a Stop."""
        remote = self.r.v.remote
        listing = self.ask("files", "--tests", test_id, right=lambda a: isinstance(a.get("base"), str) and isinstance(
            a.get("files"), list) and all(isinstance(f, dict) and isinstance(f.get("path"), str) and isinstance(
                f.get("size"), int) for f in a["files"]))
        problem = remote.listing_problem(listing["files"])
        if problem:
            raise rj.JobError("failed", f"The rented machine names files that cannot be fetched: {problem}")
        folder.mkdir(parents=True, exist_ok=True)

        def lacking() -> list[str]:
            return [f["path"] for f in listing["files"] if not (folder / f["path"]).is_file()
                    or (folder / f["path"]).stat().st_size != f["size"] or not f["path"].startswith("images/")]
        names = lacking()
        if names:
            target = self.target()
            most, look = (jr.WORK_WAIT, self.step) if until is None else (until - jr.clock(), None)
            self.copy(most, lambda: self.r.fleet.fetch(target, str(listing["base"]), names, folder), FETCHING, look)
        if any(p.startswith("images/") or not (folder / p).is_file() and p == "results.json" for p in lacking()):
            raise Unanswered("not every picture and result arrived")

    def results(self, folder: Path) -> dict:
        """jobs_test's, once every picture results.json names is a plain file name below the test's folder."""
        r = jc.read_json(folder / "results.json") or {}
        if not isinstance(r.get("cells"), list):
            raise rj.JobError("failed", "The results of the LoRA test cannot be read.")
        for c in r["cells"]:
            if not isinstance(c, dict) or not self.r.v.remote.safe_relative(str(c.get("image") or "")):
                raise rj.JobError("failed", "The results of the LoRA test name a file that is not one of its own.")
        return super().results(folder)

    # -- the step

    def run(self) -> dict:
        """From the moment the rental is in this command's job.json, every way out but two ends the machine, also an error
        nobody thought of: being let go (a Resume goes on), and `busy` (an older program runs the sends, so nothing can be
        ended now; a Resume goes on here too)."""
        jr.resumed(self.job)
        try:
            return self.work()
        except rj.Stopped:
            raise  # (end() ends the machine, or it is let go)
        except (Exception, SystemExit) as e:
            if self.mine() and not (isinstance(e, rj.JobError) and e.code in ("busy", "rental-left", "rental-unclear")):
                jr.log(f"{type(e).__name__}: {e}")
                self.close()
            raise

    def mine(self) -> bool:
        """This command still has the machine to end."""
        return self.job.long.open and self.r.known(self.use) is not None

    def close(self) -> None:
        """finish() after an error, which a second error must not prevent. rental-left and the like pass: they say more."""
        for _ in range(CLOSE_TRIES):
            try:
                return self.finish(False)
            except (rj.Stopped, rj.JobError):
                raise
            except (Exception, SystemExit) as e:  # noqa: BLE001 - (a full drive, a file another program holds)
                jr.log(f"the machine could not be ended yet: {type(e).__name__}: {e}")
                jr.pause(self.job, jr.BEAT)
        rental = self.r.known(self.use)
        if rental["state"] not in jr.SETTLED:
            if self.r.in_use(self.use, ask=True):
                self.r.taken(self.use)
            try:
                self.r.market.stop(rental["instance"])
            except (Exception, SystemExit) as e:  # noqa: BLE001
                jr.log(f"{type(e).__name__}: {e}")
            self.r.left(self.use)

    def work(self) -> dict:
        job, long = self.job, self.job.long
        if long.open and self.r.known(self.use) is None:  # killed before the machine was taken over
            long.ended()
        elif long.state == "ended" and self.r.known(self.use) is not None:
            folder = self.named()[1]
            if self.complete(folder):
                return self.results(folder)  # (only result.json was not written yet)
            raise rj.JobError("job-lost", GONE)
        if not long.open:
            self.problems_first()
            self.take_over()
        elif self.r.sync(self.use)["state"] in jr.SETTLED or self.r.ending(self.use) is not None:
            return self.ending_under_way()
        else:
            self.problems_first()
            job.note("The LoRA test goes on: the pictures it finished are kept.", "info")
        summary = self.test_there()
        self.finish(True)
        return summary

    def ending_under_way(self) -> dict:
        """A command that was killed while the machine ended, or a machine that ended meanwhile: the results when they are
        here, and the ending to its end."""
        folder = self.named()[1]
        good = self.complete(folder)
        summary = self.results(folder) if good else None
        self.finish(good)
        if summary is None:
            raise rj.JobError("job-lost", "The rented machine ended before the LoRA test was done.")
        return summary

    def take_over(self) -> None:
        """Looks whether the machine can do the test, then writes it into this command's job.json: from now on this
        command ends it."""
        job, r = self.job, self.r
        job.progress("Looking at the rented machine")
        for _ in range(3):  # (the first look reads vast.ai's list)
            r.beat()
            rental = r.record(self.use)
            if rental is None or rental["state"] == "running":
                break
            jr.pause(job, jr.BEAT)
        if rental is None or rental["state"] != "running" or r.ending(self.use) is not None:
            raise rj.JobError("job-lost", GONE)
        for code, message in too_long(rental, picture_count(job.request, job.source)):
            raise rj.JobError(code, message)
        if not r.held(self.use):  # (somebody else uses it or ends it)
            raise rj.JobError("job-lost", GONE)
        name = f"t{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        job.long.ask(uses=self.use, test=name, folder=str(r.fleet.pulls / str(rental["instance"]) / "_tests" / name))
        job.rental(self.use, **rental)
        job.long.started()

    def test_there(self) -> dict:
        test_id, folder = self.named()
        self.begin(test_id)
        st = self.follow(test_id)
        self._late = True
        try:
            self.again(lambda: self.fetch(test_id, folder), FETCHING)
        except rj.JobError as e:
            if st.get("state") == "done" or e.code == "busy":  # (else the reason the test ended says more)
                raise
        if st.get("state") == "done":
            return self.results(folder)
        if self._over:
            raise rj.JobError("over-limit", "The approved hours of the rented machine were over before the LoRA test was "
                                            "done. The pictures it finished are in its folder in the Trainer's downloads.")
        jr.log(f"the test ended {st.get('state')}: {st.get('error') or st.get('reason')}")
        if st.get("state") == "refused":
            raise rj.JobError("failed", "The LoRA test refused these saves; its reason is in the log.")
        raise rj.JobError("failed", "The LoRA test failed on the rented machine; the log says why.", retry=True)

    def finish(self, good: bool) -> None:
        """The ending the approval names. After a test that failed as well: nothing else will use the machine."""
        r = self.r
        rental = r.sync(self.use)
        if rental["state"] in jr.SETTLED:
            e = r.ending(self.use) or {}
        else:
            e = r.finish(self.use, self.then, AFTER_WAIT, "Ending the rented machine")
        r.tell(e, self.use, price=not e.get("error"))
        self.job.long.ended()
        if good and e.get("error") == "files-missing":  # (the results are here: a Resume ends with done)
            r.files_missing(self.use, e)
        if e.get("error"):
            self.job.note(f"{e['text']} {r.price_text(self.use)}", "warning")

    def save_test(self, until: float) -> bool:
        """Ends the test and fetches what it has, until `until` (jr.clock). Whether it is over (else it still makes files
        there)."""
        test_id, folder = self.named()
        over = self.halt(test_id, until - jr.clock())
        if over and self.status(test_id) is None:
            return True  # (it was never started: there is nothing to fetch)
        self.fetch(test_id, folder, until)
        return over

    def end(self) -> None:
        """Stop: the test finishes its picture, what it has comes here, the machine is stopped, or deleted when that was
        approved."""
        job, r = self.job, self.r
        rental = r.known(self.use) and r.sync(self.use)
        jr.stopped_at(job)
        if rental is None or rental["state"] in jr.SETTLED:
            job.long.ended()
            return
        fetched, until = False, jr.clock() + STOP_WAIT
        if rental["state"] == "running" and r.ending(self.use) is None:
            for _ in range(2):
                if jr.clock() >= until:
                    break
                try:
                    fetched = self.save_test(until)
                    break
                except (Exception, SystemExit) as e:  # noqa: BLE001 - (the machine is ended whatever became of it)
                    jr.log(f"{type(e).__name__}: {e}")
        r.finish_stop(self.use, self.then, fetched, END_WAIT)
        job.long.ended()
