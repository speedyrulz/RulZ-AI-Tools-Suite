"""`rental-end`: what becomes of the machines that `caption` steps rented (docs/job-contract.md, "Rentals"; docs/workflow-steps.md
in the suite repository, "On a rented machine"). The runner starts it whenever a workflow comes to rest with a rental that is
not settled, and again after a failure: it is safe to repeat in a new folder and to be killed.

Before it touches a machine it holds the folder of every rental (jobs_rent.Folder), so that no `caption` command works with
one of them, and it has written them all into its own job.json. It writes nothing into the result folder of another step. The
captions it fetches stay in the rental's folder, where a Resume of the step finds them."""
from __future__ import annotations

from pathlib import Path

from . import jobs_rent as jr
from . import rulz_job as rj

MOST = 9000.0  # seconds for all of them: under the three hours the runner gives this command
EACH = 1200.0  # seconds one of them may need besides the time finish() is given
MISSING_MOST = 1000  # names of missing files in the result, per machine


def recorded(key: str, folders: list[str]) -> dict | None:
    """The rental as the steps that used it, and its own folder, wrote it down. `deleted` and `none` are final; else one that
    knows the machine's number goes first, then the newest. What cannot be read is passed over."""
    found = []

    def add(r, path: Path) -> None:
        if isinstance(r, dict) and r.get("key") == key and rj._rental_ok(r):
            try:
                at = path.stat().st_mtime
            except OSError:
                at = 0.0
            found.append(((r["state"] in ("deleted", "none"), r["instance"] is not None, at), r))

    f = jr.Folder(key)
    add(f.rental, f.path / "rental.json")
    for folder in folders:
        path = Path(folder) / "job.json"
        try:
            data = rj._read_json(path, 8 * 1024 * 1024)
        except (OSError, ValueError):
            continue
        for r in data.get("rentals") if isinstance(data, dict) and isinstance(data.get("rentals"), list) else []:
            add(r, path)
    return {k: max(found, key=lambda x: x[0])[1][k] for k in jr.FIELDS} if found else None


def worst(errors: list[rj.JobError]) -> rj.JobError:
    """Of several errors the one to tell: a machine that may run says more."""
    order = ("rental-left", "rental-unclear")
    return min(errors, key=lambda e: order.index(e.code) if e.code in order else len(order))


class End:
    def __init__(self, job: rj.Job):
        self.job, self.r = job, jr.rentals(job)
        self.wanted, self.then = job.settings["rentals"], job.settings["then"]

    def run(self) -> dict:
        job, r = self.job, self.r
        jr.resumed(job)
        unknown = self.write_down()
        keys, began = [w["key"] for w in self.wanted if w["key"] not in unknown], jr.clock()
        out, errors = [], []
        for n, key in enumerate(keys):
            left = (MOST - (jr.clock() - began)) / (len(keys) - n)
            try:
                missing = self.one(key, max(120.0, min(2 * jr.END_WAIT, left - EACH)))
                out.append({"key": key, "state": r.known(key)["state"], "missing": missing[:MISSING_MOST]})
            except rj.Stopped:
                raise
            except Exception as e:  # noqa: BLE001 - (the other machines cost money too)
                jr.log(f"{type(e).__name__}: {e}")
                errors.append(e if isinstance(e, rj.JobError) else
                              rj.JobError("failed", "Something went wrong while a rented machine was ended.", retry=True))
        if unknown:
            errors.append(rj.JobError("rental-unclear", "Nothing on this PC says which machine at vast.ai belongs to "
                                                        f"{len(unknown)} of the rentals. Look at your instances on vast.ai."))
        if all(x["state"] in jr.SETTLED for x in job.long.rentals):
            job.long.ended()
        for key in keys:
            if r.known(key)["state"] in ("deleted", "none"):
                jr.tidy(r.folder(key))
        if errors:
            raise worst(errors)
        return {"rentals": out}

    def write_down(self) -> set[str]:
        """Holds the folder of every rental and writes them all into this command's own job.json, before a machine is touched.
        Answers the keys nobody knows; for those nothing is made or changed."""
        job, r, found, unknown = self.job, self.r, {}, set()
        for w in self.wanted:
            key = w["key"]
            if r.known(key) is None and recorded(key, w["steps"]) is None:
                unknown.add(key)
                continue
            r.folder(key).take()
            # (read again: another command may have written until now, and its word can be newer than this one's own)
            now = recorded(key, w["steps"])
            if now is None and r.known(key) is None:
                raise rj.JobError("failed", "The Captioner's own record of the rented machine cannot be read now.", retry=True)
            found[key] = now
        if found and not job.long.open:
            job.long.ask()
        for key, now in found.items():
            if r.known(key) is None:
                job.rental(key, **now)
            else:
                r.learn(key, now)
        if found:
            job.long.started()
        return unknown

    def one(self, key: str, within: float) -> list[str]:
        """Ends one rental as asked. Answers the names of the results that are not proven to be on this PC."""
        r = self.r
        if r.known(key)["state"] in ("deleted", "none"):
            return []
        if self.then == "dismiss":
            self.dismiss(key)
            return []
        if r.known(key)["instance"] is None:
            r.adopt(key)
        if self.then == "delete-anyway":
            if r.ending(key, within, True, anyway=True):
                return []
            self.job.note("vast.ai did not confirm in time that the rented machine was deleted. It is stopped instead.", "warning")
            if not r.ending(key, jr.STOP_WAIT, False):
                r.left(key)
            return []
        if r.see(key) == "gone":
            return []
        missing = r.finish(key, self.then, within)
        if missing and self.then == "delete":
            self.job.note(r.files_missing(key, missing), "warning")
        return missing

    def dismiss(self, key: str) -> None:
        """Closes a rent nobody knows the answer of, after one more look. A machine that is there after all is not
        dismissed: it costs money."""
        r, began = self.r, jr.clock()
        while r.known(key)["instance"] is None:
            state, _ = r.look(key)
            if state == "absent" and jr.now() - (r.known(key)["startedAt"] or 0) / 1000 >= jr.SEARCH:
                r.note(key, state="none")  # (vast.ai had its time to list it)
                return
            if jr.clock() - began >= 2 * jr.SEARCH:
                r.unclear(key)
            if state != "up":
                self.job.progress("Looking once more for the machine")
                jr.pause(self.job, jr.SEARCH_EVERY)
        if r.known(key)["state"] not in ("deleted", "none"):
            raise rj.JobError("rental-left", f"vast.ai did rent this machine: it is number {r.known(key)['instance']}. End it "
                                             "instead.")

    def end(self) -> None:
        """Stop: a machine that still runs is stopped, also when it was to be deleted: the runner asks again for the delete.
        Exit 3 only when none may still run."""
        job, r, errors = self.job, self.r, []
        since = jr.stopped_at(job)
        for x in sorted(job.long.rentals, key=lambda x: x["instance"] is None):
            key = x["key"]
            if x["state"] in jr.SETTLED:
                continue
            try:
                r.folder(key).take()
                if x["instance"] is None:
                    r.adopt(key)
                r.finish(key, "stop", max(0.0, 300.0 - (jr.now() - since)))
            except rj.JobError as e:
                errors.append(e)
        if errors:
            raise worst(errors)
        job.long.ended()


def run(job: rj.Job) -> dict:
    return End(job).run()


def end(job: rj.Job) -> None:
    End(job).end()
