"""`rental-end`: what becomes of the machines a workflow rented (docs/job-contract.md, "Rentals"; docs/workflow-steps.md in
the suite repository, "On a rented machine"). The runner starts it whenever a workflow comes to rest with a rental that is
not settled, and again after a failure: it is safe to repeat in a new folder and to be killed.

Every rental of the request is written into this command's own job.json before a machine is touched. The app's own sends
end the machines (SendManager.end_rental); a rental the app has no record of any more is only looked up on vast.ai's list
and stopped, whatever was asked, because nobody can say what is on it."""
from __future__ import annotations

from pathlib import Path

from . import jobs_common as jc
from . import jobs_rent as jr
from . import rulz_job as rj

MOST = 9000.0  # seconds for all of them: under the three hours the runner gives this command
STOP_MOST = 1500.0  # after a Stop
MISSING_MOST = 1000  # names of missing files in the result, per machine
TEXT = {"stop": "Stopping the rented machine", "delete": "Ending the rented machine",
        "delete-anyway": "Deleting the rented machine", "dismiss": "Looking once more for the machine"}


def from_steps(key: str, folders: list[str]) -> dict | None:
    """The rental as the steps that used it wrote it down: the newest job.json that has it; one that knows the machine's
    number before one that does not. A folder without a readable job.json is passed over."""
    found = []
    for folder in folders:
        path = Path(folder) / "job.json"
        data = jc.read_json(path) or {}
        for r in data.get("rentals") or [] if isinstance(data.get("rentals"), list) else []:
            if isinstance(r, dict) and r.get("key") == key and rj._rental_ok(r):
                try:
                    at = path.stat().st_mtime
                except OSError:
                    at = 0.0
                found.append(((r["state"] in ("deleted", "none"), r["instance"] is not None, at), r))
    if not found:
        return None
    return {k: max(found, key=lambda x: x[0])[1][k] for k in jr.FIELDS}


class End:
    def __init__(self, job: rj.Job):
        self.job = job
        self.wanted = job.settings["rentals"]
        self.then = job.settings["then"]
        self.r = jr.rentals(job)

    def run(self) -> dict:
        job, r = self.job, self.r
        unknown = self.write_down()
        # side by side: comparing the files of one machine may take 40 minutes, and the runner waits three hours for all
        got = r.drive_all([w["key"] for w in self.wanted if w["key"] not in unknown], self.one, MOST)
        out, errors = [], []
        for key, e in got.items():
            if isinstance(e, rj.JobError):
                errors.append(e)
                continue
            r.tell(e, key)
            if e.get("error") and not r.paths(e):
                job.note(f"{e['text']} {r.price_text(key)}", "warning")
            out.append({"key": key, "state": r.known(key)["state"], "missing": r.paths(e)[:MISSING_MOST]})
        if unknown:
            errors.append(rj.JobError("rental-unclear", "Nothing on this PC says which machine at vast.ai belongs to "
                                                        f"{len(unknown)} of the rentals. Look at your instances on vast.ai."))
        for e in sorted(errors, key=lambda e: e.code != "rental-left"):  # (a machine that may run says more)
            raise e
        job.long.ended()
        order = [w["key"] for w in self.wanted]
        return {"rentals": sorted(out, key=lambda x: order.index(x["key"]))}

    def write_down(self) -> set[str]:
        """Every rental into this command's own job.json, before a machine is touched. Answers the keys nobody knows."""
        job, r, unknown = self.job, self.r, set()
        if not job.long.open:
            job.long.ask()
        for w in self.wanted:
            key = w["key"]
            try:
                now = r.record(key)
            except (Exception, SystemExit) as e:  # noqa: BLE001 - (vast.ai or a file of the app does not answer now)
                jr.log(f"{type(e).__name__}: {e}")
                now = None
            old = r.known(key) or from_steps(key, w["steps"])
            if now is None and old is None:
                unknown.add(key)
            elif r.known(key) is None:
                if now is None or (old and old["instance"] is not None and now["instance"] is None):
                    now = old
                job.rental(key, **now)
        job.long.started()
        return unknown

    def one(self, key: str, most: float):
        """Ends one rental as asked (a generator for Rentals.drive_all); returns the ending ({} when there was none)."""
        r, then, text = self.r, self.then, TEXT[self.then]
        rental = r.sync(key)
        if rental["state"] in ("deleted", "none"):
            return {}
        if then == "dismiss":
            return (yield from self.dismiss(key, text))
        while True:
            try:
                known = r.send(key) is not None
                break
            except jr.Unreadable:
                yield text
        if not known:
            yield from r.drifting(key, most)
            if then != "stop" and r.known(key)["state"] == "stopped":
                self.job.note("The Trainer has no record of what is on this machine any more, so it was stopped and not "
                              f"deleted. {r.price_text(key)}", "warning")
            return {}
        if rental["state"] == "stopped" and then == "stop":
            return {}
        while rental["state"] in ("asked", "unclear") and r.searching(key):  # up to ten minutes, then rental-unclear
            yield "Looking on vast.ai whether the machine was rented"
            rental = r.sync(key)
        if rental["state"] in ("deleted", "none"):
            return {}
        if then == "delete-anyway" and rental["instance"] is None:
            r.unclear(key)
        return (yield from r.finishing(key, then, most, text, confirm=rental["instance"] if then == "delete-anyway" else None))

    def dismiss(self, key: str, text: str):
        """Closes a rent nobody knows the answer of, after one more look. A machine that is there after all is not
        dismissed: it costs money."""
        r = self.r
        began = jr.clock()
        while jr.clock() - began < 2 * jr.SEARCH:  # (the app's own ten minutes of looking may still go on)
            try:
                rental, i, known = r.sync(key), r.intent(key), r.send(key, float("inf")) is not None
            except (jr.Unreadable, r.v.market.MarketError) as e:  # (closing a rent for good takes the app's whole record)
                jr.log(e)
                yield text
                continue
            if rental["instance"] is not None or rental["state"] == "none":
                break
            if i is None:
                if not known and not self.listed(rental["label"]):
                    self.job.rental(key, state="none")
                break
            if i["state"] == "unresolved":
                try:
                    if not r.market.check_intent(i["label"])["found"]:
                        r.market.dismiss_intent(i["label"])
                        self.job.rental(key, state="none")
                        break
                except r.v.market.MarketError as e:
                    jr.log(e.message)
            yield text
        rental = r.known(key)
        if rental["state"] == "none":
            return {}
        if rental["instance"] is None:
            r.unclear(key)
        raise rj.JobError("rental-left", f"vast.ai did rent this machine: it is number {rental['instance']}. End it instead.")

    def listed(self, label: str) -> bool:
        """Whether vast.ai lists a machine with this label; True as well when it does not say."""
        try:
            return any(x["label"] == label for x in self.r.market.instances())
        except self.r.v.market.MarketError as e:
            jr.log(e.message)
            return True

    def end(self) -> None:
        """Stop: a machine that still runs is stopped, also when it was to be deleted: the runner asks again for the
        delete. Exit 3 only when none may still run."""
        job, r = self.job, self.r
        keys = [x["key"] for x in job.long.rentals if (r.sync(x["key"]) or x)["state"] not in jr.SETTLED]
        got = r.drive_all(keys, lambda key, most: r.finishing(key, "stop", most, "Stopping the rented machine", stopping=True),
                          STOP_MOST, stopping=True, first=True)
        for e in sorted((e for e in got.values() if isinstance(e, rj.JobError)), key=lambda e: e.code != "rental-left"):
            raise e
        job.long.ended()


def run(job: rj.Job) -> dict:
    return End(job).run()


def end(job: rj.Job) -> None:
    End(job).end()
