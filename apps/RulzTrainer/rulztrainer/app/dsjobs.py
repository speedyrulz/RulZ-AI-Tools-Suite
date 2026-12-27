"""The Datasets routes' long work as jobs (docs/new-ui-contract.md, "Phase 5: Datasets", Jobs): a copy from a folder,
a Hugging Face zip download (slice 2 adds a check and a look scan), a zip into Google Drive ("drive"). Each job runs in
a daemon thread of its own; the page polls GET /api/v1/datasets/jobs/{id} every second while it runs. The LoRAs that go
to and from Google Drive are such jobs too, in a store of their own (drivelibroutes.py).

A job is {"id", "dataset_id", "kind", "state", "progress", "text", "result"?, "error"?}: state "running", "done",
"failed" or "cancelled"; progress 0..1. One job per dataset and kind at a time (another start is refused: Busy).
Finished jobs are kept 10 minutes, then forgotten. A job's record holds only what its work returns or says: the work
never puts a password or a path the page did not send into it (the routes' rule)."""
from __future__ import annotations

import secrets
import threading
import time
from typing import Any, Callable

KINDS = ("copy", "hf", "drive", "check", "look")
KEEP_SECONDS = 600.0  # a finished job is answered this long after it ended


class Busy(Exception):
    """A job of that kind already runs on that dataset (its view in .job)."""

    def __init__(self, job: dict):
        super().__init__("busy")
        self.job = job


class Cancelled(Exception):
    """Raised by a job's work when it stopped because Cancel was pressed (the job ends "cancelled")."""


class Context:
    """What a job's work is handed: progress(fraction, text), cancelled() and cancel, the threading.Event behind it
    (for work that waits on one, as rulz_drive's does)."""

    def __init__(self, job: dict, lock: threading.Lock, cancel: threading.Event):
        self._job, self._lock, self.cancel = job, lock, cancel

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
        return self.cancel.is_set()


class Jobs:
    """The jobs of this process (one store per mounted API)."""

    def __init__(self, keep: float = KEEP_SECONDS, clock: Callable[[], float] = time.monotonic,
                 scrub: Callable[[str], str] | None = None, kinds: tuple = KINDS):
        self.keep, self.clock, self.kinds = float(keep), clock, tuple(kinds)
        self.scrub = scrub or (lambda text: str(text)[:400])
        self._jobs: dict[str, dict] = {}
        self._cancels: dict[str, threading.Event] = {}  # of the running ones (a job's record is plain data)
        self._lock = threading.Lock()

    @staticmethod
    def _view(job: dict) -> dict:
        out = {k: job[k] for k in ("id", "dataset_id", "kind", "state", "progress", "text")}
        out.update(job["_about"])
        if "result" in job:
            out["result"] = job["result"]
        for key in ("error", "error_kind"):
            if key in job:
                out[key] = job[key]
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

    def all(self) -> list[dict]:
        """Every job that is kept, newest first."""
        with self._lock:
            self._expire()
            return [self._view(j) for j in reversed(self._jobs.values())]

    def start(self, dataset_id: str, kind: str, work: Callable[[Context], Any], text: str = "",
              name: str = "", about: dict | None = None) -> dict:
        """Start `work(ctx)` as a job: its return value is the result (a dict), Cancelled ends it "cancelled", another
        exception "failed" with the error's text (through `scrub`), and its `kind` as "error_kind" when it has one that
        is a text ("password": the page asks for it). about: more fields of its view, which do not change. Raises Busy
        when a job of that kind runs on that dataset."""
        if kind not in self.kinds:
            raise ValueError(f"unknown job kind {kind!r}")
        with self._lock:
            self._expire()
            for j in self._jobs.values():
                if j["state"] == "running" and j["dataset_id"] == dataset_id and j["kind"] == kind:
                    raise Busy(self._view(j))
            job = {"id": secrets.token_hex(8), "dataset_id": dataset_id, "kind": kind, "state": "running",
                   "progress": 0.0, "text": str(text)[:400], "_ended": 0.0, "_about": dict(about or {})}
            self._jobs[job["id"]] = job
            cancel = self._cancels[job["id"]] = threading.Event()
            view = self._view(job)
        ctx = Context(job, self._lock, cancel)

        def run() -> None:
            try:
                result = work(ctx)
            except Cancelled as e:
                self._end(job, "cancelled", error=str(e) or "Cancelled.")
            except Exception as e:  # noqa: BLE001 - whatever the work raised ends the job, never the server
                kind_ = getattr(e, "kind", None)
                self._end(job, "failed", error=self.scrub(str(e) or type(e).__name__),
                          error_kind=kind_ if isinstance(kind_, str) else None)
            else:
                state = "cancelled" if ctx.cancelled() and isinstance(result, dict) and result.get("cancelled") \
                    else "done"
                self._end(job, state, result=result)

        threading.Thread(target=run, name=f"rulz-ds-{kind}-{job['id']}", daemon=True).start()
        return view

    def _end(self, job: dict, state: str, result=None, error: str | None = None,
             error_kind: str | None = None) -> None:
        with self._lock:
            job["state"] = state
            job["_ended"] = self.clock()
            self._cancels.pop(job["id"], None)
            if state == "done":
                job["progress"] = 1.0
            if result is not None:
                job["result"] = result
            if error_kind:
                job["error_kind"] = error_kind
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
                self._cancels[job_id].set()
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
