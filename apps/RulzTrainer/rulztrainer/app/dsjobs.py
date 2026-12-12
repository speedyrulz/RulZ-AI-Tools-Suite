"""The Datasets routes' long work as jobs (docs/new-ui-contract.md, "Phase 5: Datasets", Jobs): a copy from a folder,
a Hugging Face zip download (slice 2 adds a check and a look scan). Each job runs in a daemon thread of its own; the
page polls GET /api/v1/datasets/jobs/{id} every second while it runs.

A job is {"id", "dataset_id", "kind", "state", "progress", "text", "result"?, "error"?}: state "running", "done",
"failed" or "cancelled"; progress 0..1. One job per dataset and kind at a time (another start is refused: Busy).
Finished jobs are kept 10 minutes, then forgotten. A job's record holds only what its work returns or says: the work
never puts a password or a path the page did not send into it (the routes' rule)."""
from __future__ import annotations

import secrets
import threading
import time
from typing import Any, Callable

KINDS = ("copy", "hf", "check", "look")
KEEP_SECONDS = 600.0  # a finished job is answered this long after it ended


class Busy(Exception):
    """A job of that kind already runs on that dataset (its view in .job)."""

    def __init__(self, job: dict):
        super().__init__("busy")
        self.job = job


class Cancelled(Exception):
    """Raised by a job's work when it stopped because Cancel was pressed (the job ends "cancelled")."""


class Context:
    """What a job's work is handed: progress(fraction, text) and cancelled()."""

    def __init__(self, job: dict, lock: threading.Lock):
        self._job, self._lock = job, lock

    def progress(self, fraction: float | None = None, text: str | None = None) -> None:
        with self._lock:
            if fraction is not None:
                try:
                    self._job["progress"] = max(0.0, min(1.0, float(fraction)))
                except (TypeError, ValueError):
                    pass
            if text is not None:
                self._job["text"] = str(text)[:400]

    def cancelled(self) -> bool:
        return bool(self._job.get("_cancel"))


class Jobs:
    """The jobs of this process (one store per mounted API)."""

    def __init__(self, keep: float = KEEP_SECONDS, clock: Callable[[], float] = time.monotonic,
                 scrub: Callable[[str], str] | None = None):
        self.keep, self.clock = float(keep), clock
        self.scrub = scrub or (lambda text: str(text)[:400])
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _view(job: dict) -> dict:
        out = {k: job[k] for k in ("id", "dataset_id", "kind", "state", "progress", "text")}
        if "result" in job:
            out["result"] = job["result"]
        if "error" in job:
            out["error"] = job["error"]
        return out

    def _expire(self) -> None:
        now = self.clock()
        for jid in [j for j, job in self._jobs.items()
                    if job["state"] != "running" and now - job["_ended"] > self.keep]:
            del self._jobs[jid]

    def running(self, dataset_id: str, kind: str | None = None) -> list[dict]:
        with self._lock:
            return [self._view(j) for j in self._jobs.values() if j["state"] == "running"
                    and j["dataset_id"] == dataset_id and (kind is None or j["kind"] == kind)]

    def start(self, dataset_id: str, kind: str, work: Callable[[Context], Any], text: str = "",
              name: str = "") -> dict:
        """Start `work(ctx)` as a job: its return value is the result (a dict), Cancelled ends it "cancelled", another
        exception "failed" with the error's text (through `scrub`). Raises Busy when a job of that kind runs on that
        dataset."""
        if kind not in KINDS:
            raise ValueError(f"unknown job kind {kind!r}")
        with self._lock:
            self._expire()
            for j in self._jobs.values():
                if j["state"] == "running" and j["dataset_id"] == dataset_id and j["kind"] == kind:
                    raise Busy(self._view(j))
            job = {"id": secrets.token_hex(8), "dataset_id": dataset_id, "kind": kind, "state": "running",
                   "progress": 0.0, "text": str(text)[:400], "_cancel": False, "_ended": 0.0}
            self._jobs[job["id"]] = job
            view = self._view(job)
        ctx = Context(job, self._lock)

        def run() -> None:
            try:
                result = work(ctx)
            except Cancelled as e:
                self._end(job, "cancelled", error=str(e) or "Cancelled.")
            except Exception as e:  # noqa: BLE001 - whatever the work raised ends the job, never the server
                self._end(job, "failed", error=self.scrub(str(e) or type(e).__name__))
            else:
                state = "cancelled" if job.get("_cancel") and isinstance(result, dict) and result.get("cancelled") \
                    else "done"
                self._end(job, state, result=result)

        threading.Thread(target=run, name=f"rulz-ds-{kind}-{job['id']}", daemon=True).start()
        return view

    def _end(self, job: dict, state: str, result=None, error: str | None = None) -> None:
        with self._lock:
            job["state"] = state
            job["_ended"] = self.clock()
            if state == "done":
                job["progress"] = 1.0
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = error
                job["text"] = error

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            self._expire()
            job = self._jobs.get(job_id)
            return self._view(job) if job is not None else None

    def cancel(self, job_id: str) -> dict | None:
        """Ask a running job to stop (its work looks at cancelled() between steps); a finished one is answered as it
        is. None for an unknown id."""
        with self._lock:
            self._expire()
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["state"] == "running":
                job["_cancel"] = True
                job["text"] = "Stopping..."
            return self._view(job)

    def wait(self, job_id: str, timeout: float = 10.0) -> dict | None:
        """The job's view once it is no longer running (or after `timeout` seconds): for tests and the demo."""
        end = time.monotonic() + timeout
        while True:
            view = self.get(job_id)
            if view is None or view["state"] != "running" or time.monotonic() > end:
                return view
            time.sleep(0.01)
