"""Which jobs a ComfyUI server has finished, which of them failed, and when its queue is done. Pure logic, no Qt.

The answers of ``GET /api/jobs`` (and of ``GET /history`` for a ComfyUI without it) become ``Job``s. Only what a
message or a log line needs is kept: the inputs and the traceback of a failure are dropped here, so they can
never reach either.

``JobTracker`` follows one run of one server. It says when the jobs should be read, which of the finished ones
are new (those of its first answer are not: they ended before the launcher looked), and when a queue has
finished, by the same rule as a stop that waits for the queue (afterqueue.py). ``FailureLimiter`` allows one
"job failed" message a minute for each server.

The history can be cleared, and ComfyUI keeps none over a restart, so a job can only be counted while it is in
the newest ``JOBS_LIMIT`` (or ``HISTORY_LIMIT``) entries at one of the reads.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Callable

from .afterqueue import count_reading, queue_done

DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"

# /api/jobs sorts by the time a job was queued, and one queued earlier can finish later (another was put in front
# of it). It is missed only when this many jobs queued after it have finished before it.
JOBS_LIMIT = 100
# An old ComfyUI without the status filter also lists the jobs that wait, so more are asked for.
UNFILTERED_LIMIT = 500
# /history is in the order the jobs finished, but holds whole workflows: only a few. More than this many jobs
# between two reads (5 s apart while the queue changes) are not all seen.
HISTORY_LIMIT = 10

READ_EVERY = 3              # also without a change of the queue: every third round
POST_IDLE_TRIES = 3         # failed reads after the queue went idle before it is told without them
MAX_SEEN = 2000             # job ids remembered for one run
OLD_MARGIN_MS = 5 * 60 * 1000   # an unknown job that ended this long before the first answer is old
MESSAGE_GAP = 60.0          # seconds between two "job failed" messages of one server
HELD_SECONDS = 300.0        # a failure that could not be told for this long is not told any more
MAX_SPAN_MS = 7 * 24 * 3600 * 1000   # job times further apart than this are a wrong clock, not a queue
MIN_QUEUE_SECONDS = 60.0    # a shorter queue without a failure is not worth a message
MAX_LOG_LINES = 20          # jobs logged at once
_REASON_CHARS = 120


@dataclass(frozen=True)
class Job:
    """One finished job. Times are milliseconds on the server's clock, None when it did not say."""
    id: str
    outcome: str                  # DONE, FAILED or CANCELLED
    created: int | None = None
    started: int | None = None
    ended: int | None = None
    node: str = ""
    reason: str = ""
    error: str = field(default="", compare=False)   # the exception's type name, for the phone alerts

    @property
    def seconds(self) -> float | None:
        if self.started is None or self.ended is None or self.ended < self.started:
            return None
        return (self.ended - self.started) / 1000


# -- parsing ----------------------------------------------------------------
def _ms(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return int(value) if value > 0 else None


def _line(value, limit: int = _REASON_CHARS) -> str:
    """The first line with text in it, without control characters, cut to ``limit``."""
    if not isinstance(value, str):
        return ""
    for line in value[:4000].splitlines():
        text = " ".join("".join(c if c.isprintable() else " " for c in line).split())
        if text:
            return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."
    return ""


def _job_id(value) -> str:
    return value if isinstance(value, str) and 0 < len(value) <= 200 else ""


def _failure(error: dict) -> tuple[str, str, str]:
    """(node type, short reason, error type) of an ``execution_error``."""
    full = _line(error.get("exception_type"))
    kind = full.rsplit(".", 1)[-1]
    if kind.endswith("OutOfMemoryError") or kind == "OOM_ERROR":
        reason = "out of memory"
    else:
        reason = _line(error.get("exception_message")) or kind
    return _line(error.get("node_type"), 80), reason, full


def parse_jobs(data) -> list[Job] | None:
    """The finished jobs of a ``GET /api/jobs`` answer; None when it is not that shape. A "failed" job without
    an error is what some versions call an interrupted one: it counts as cancelled, never as a failure."""
    entries = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return None
    jobs = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        job_id, status = _job_id(entry.get("id")), entry.get("status")
        if not job_id or status not in ("completed", "failed", "cancelled"):
            continue   # one that waits or runs, or junk
        error = entry.get("execution_error")
        outcome = DONE if status == "completed" else CANCELLED
        node = reason = kind = ""
        if status == "failed" and isinstance(error, dict) and error:
            outcome = FAILED
            node, reason, kind = _failure(error)
        jobs.append(Job(job_id, outcome, _ms(entry.get("create_time")), _ms(entry.get("execution_start_time")),
                        _ms(entry.get("execution_end_time")), node, reason, kind))
    return jobs


def parse_history(data) -> list[Job] | None:
    """The same from a ``GET /history`` answer (job id -> entry); None when it is not that shape."""
    if not isinstance(data, dict):
        return None
    jobs, entries = [], 0
    for key, entry in data.items():
        if not isinstance(entry, dict) or not any(k in entry for k in ("prompt", "outputs", "status")):
            continue
        entries += 1
        job_id = _job_id(key)
        if not job_id:
            continue
        status = entry.get("status")
        status = status if isinstance(status, dict) else {}
        error, interrupted, started, ended = None, False, None, None
        messages = status.get("messages")
        for message in messages if isinstance(messages, list) else ():
            if not (isinstance(message, (list, tuple)) and len(message) >= 2 and isinstance(message[1], dict)):
                continue
            name, info = message[0], message[1]
            if name == "execution_start":
                started = _ms(info.get("timestamp"))
            elif name in ("execution_success", "execution_error", "execution_interrupted"):
                ended = _ms(info.get("timestamp"))
                if name == "execution_error":
                    error = info
                elif name == "execution_interrupted":
                    interrupted = True
        outcome, node, reason, kind = DONE, "", "", ""
        if status.get("status_str") == "error":
            outcome = CANCELLED
            if error and not interrupted:
                outcome = FAILED
                node, reason, kind = _failure(error)
        prompt = entry.get("prompt")
        extra = prompt[3] if isinstance(prompt, (list, tuple)) and len(prompt) > 3 else None
        created = _ms(extra.get("create_time")) if isinstance(extra, dict) else None
        jobs.append(Job(job_id, outcome, created, started, ended, node, reason, kind))
    return None if data and not entries else jobs


def server_time(date_header) -> int | None:
    """The server's clock in milliseconds from a reply's ``Date`` header (to the second), None when it is
    missing or makes no sense."""
    try:
        when = parsedate_to_datetime(bytes(date_header).decode("ascii"))
        return int(when.timestamp() * 1000) if 2000 <= when.year <= 2200 else None
    except (TypeError, ValueError, IndexError, OverflowError, OSError):
        return None


# -- texts ------------------------------------------------------------------
def duration_text(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    if total < 1:
        return "less than 1 s"
    if total < 60:
        return f"{total} s"
    if total < 3600:
        minutes, rest = divmod(total, 60)
        return f"{minutes} min {rest} s" if rest else f"{minutes} min"
    hours, minutes = divmod(int(round(total / 60)), 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def failure_text(job: Job) -> str:
    """"KSampler: out of memory", or as much of it as is known."""
    return ": ".join(part for part in (job.node, job.reason.rstrip(". ")) if part)


def job_line(job: Job) -> str:
    """The log line of one finished job."""
    seconds = job.seconds
    took = "" if seconds is None else duration_text(seconds)
    if job.outcome == DONE:
        return f"Job finished in {took}." if took else "Job finished."
    after = f" after {took}" if took else ""
    if job.outcome == CANCELLED:
        return f"Job cancelled{after}."
    why = failure_text(job)
    return f"Job failed{after}: {why}." if why else f"Job failed{after}."


def job_lines(jobs: list[Job]) -> list[str]:
    """The log lines for jobs that were found together; after a long gap only the newest ones."""
    lines = [job_line(job) for job in jobs[-MAX_LOG_LINES:]]
    more = len(jobs) - len(lines)
    if more:
        lines.insert(0, f"{more} more job{'s' if more != 1 else ''} finished before these.")
    return lines


def failed_message(job: Job, more: int = 0) -> str:
    """The tray message for a failed job; ``more`` failed without a message of their own."""
    why = job.reason.rstrip(". ")
    text = "Job failed" + (f" in {job.node}" if job.node else "") + (f": {why}" if why else "") + "."
    if more:
        text += f" {more_failed_message(more)}"
    return text


def more_failed_message(count: int) -> str:
    """For the failures that had no message of their own."""
    return f"{count} more job{'s' if count != 1 else ''} failed."


@dataclass(frozen=True)
class QueueSummary:
    """A queue that is done: the jobs it ran (cancelled ones not counted) and how long it took."""
    jobs: int
    failed: int
    seconds: float
    failure_told: bool = False   # a "job failed" message was shown for one of them
    phone_told: bool = field(default=False, compare=False)   # the same for the phone alerts

    def worth_telling(self, told: bool | None = None) -> bool:
        """``told``: whether the one who is to get the message has had a "job failed" one (the tray's, when
        not given)."""
        told = self.failure_told if told is None else told
        if self.jobs <= 0 or (self.jobs == 1 and self.failed == 1 and told):
            return False   # nothing ran, or one failed job that has had its message
        return self.failed > 0 or self.seconds >= MIN_QUEUE_SECONDS

    def text(self) -> str:
        parts = [f"{self.jobs} job{'s' if self.jobs != 1 else ''}"]
        if self.failed:
            parts.append(f"{self.failed} failed")
        parts.append(duration_text(self.seconds))
        return f"Queue finished: {', '.join(parts)}"


# -- tracking ---------------------------------------------------------------
class _Queue:
    def __init__(self, now: float, idle_before: float | None = None):
        self.started = now
        self.idle_before = idle_before    # the last idle reading before it: no earlier job is part of it
        self.first_start: int | None = None   # of the counted jobs, on the server's clock
        self.last_end: int | None = None
        self.idle_count = 0
        self.idle_since = 0.0
        self.idle_round = 0
        self.read_after_idle = False
        self.tries_after_idle = 0
        self.jobs = 0
        self.failed = 0
        self.told = False
        self.phone_told = False


class JobTracker:
    """One run of one server. Feed it every status reading and every answer about the jobs."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._seen: OrderedDict[str, None] | None = None   # None until the first answer
        self._cutoff: int | None = None       # the newest end time in the first answer
        self._count: tuple[int, int] | None = None
        self._round = 0
        self._sent_round: int | None = None
        self._want = False
        self._queue: _Queue | None = None
        self._idle_reading: float | None = None
        self._misses = 0                  # missed status readings
        self._sent_misses = 0             # as it was when the last read was sent
        self._checked_misses = 0
        self._last_ids: set[str] = set()  # the jobs in the last answer
        self._counted_failed: set[str] = set()   # failed jobs of the last answer that count for the queue

    def reading(self, running: int, pending: int) -> bool:
        """One status reading. True when the jobs should be read now (then ``sent``, then ``answer``)."""
        self._round += 1
        count = (running, pending)
        changed = self._count is not None and count != self._count
        self._count = count
        busy = running + pending > 0
        queue = self._queue
        if busy:
            if queue is None:
                queue = self._queue = _Queue(self._clock(), self._idle_reading)
            count_reading(queue, True, self._clock())
            queue.read_after_idle, queue.tries_after_idle = False, 0
        elif queue is not None:
            if queue.idle_count == 0:
                queue.idle_round = self._round
            count_reading(queue, False, self._clock())
        if not busy:
            self._idle_reading = self._clock()
        if (changed or self._sent_round is None or self._round - self._sent_round >= READ_EVERY
                or (not busy and queue is not None and not queue.read_after_idle)):
            self._want = True
        return self._want

    def no_answer(self) -> None:
        """A missed status reading: the queue was unknown for that time, so it does not count as idle."""
        self._misses += 1
        if self._queue is not None:
            count_reading(self._queue, None, self._clock())
            self._queue.read_after_idle, self._queue.tries_after_idle = False, 0

    def sent(self) -> None:
        self._sent_round, self._want = self._round, False
        self._sent_misses = self._misses

    def restarted(self) -> None:
        """ComfyUI has restarted inside the same process: the jobs that waited are lost, so the open queue is
        dropped without a message. The known ids stay (a new job has a new id)."""
        self._queue = None
        self._last_ids = set()
        self._checked_misses = self._misses

    def _lost_history(self, jobs: list[Job]) -> bool:
        """The first answer after missed readings holds none of the jobs of the one before, and too few for
        new ones to have pushed them out: the history is gone because ComfyUI restarted. A history the user
        cleared, with the server answering all along, is not that."""
        if self._sent_misses <= self._checked_misses:
            return False
        self._checked_misses = self._sent_misses
        return (bool(self._last_ids) and len(jobs) < HISTORY_LIMIT
                and self._last_ids.isdisjoint(job.id for job in jobs))

    def answer(self, jobs: list[Job] | None, server_ms: int | None = None) -> list[Job]:
        """The answer to the last read (None: it failed), and the server's time when it was made. The jobs
        that are new, the oldest first."""
        if jobs is not None and self._lost_history(jobs):
            self.restarted()
            if self._count is not None and sum(self._count) > 0:
                self._queue = _Queue(self._clock())
        queue = self._queue
        after_idle = (queue is not None and queue.idle_count > 0 and self._sent_round is not None
                      and self._sent_round >= queue.idle_round)
        if jobs is None:
            if after_idle:
                queue.tries_after_idle += 1
            return []
        if after_idle:
            queue.read_after_idle = True
        self._last_ids = {job.id for job in jobs}
        first = self._seen is None
        if first:
            self._seen = OrderedDict()
            self._cutoff = max((j.ended for j in jobs if j.ended is not None), default=None)
        new = []
        for job in sorted(jobs, key=lambda j: j.ended or j.created or 0):
            known = job.id in self._seen
            self._seen[job.id] = None
            self._seen.move_to_end(job.id)
            # An entry that comes into the list because newer ones were deleted is old, not new.
            old = (self._cutoff is not None and job.ended is not None
                   and job.ended < self._cutoff - OLD_MARGIN_MS)
            if not (first or known or old):
                new.append(job)
        while len(self._seen) > MAX_SEEN:
            self._seen.popitem(last=False)
        self._counted_failed = set()
        if queue is not None:
            self._count_in(queue, new, jobs, server_ms)
        return new

    def _count_in(self, queue: _Queue, new: list[Job], jobs: list[Job], server_ms: int | None) -> None:
        """Count the new jobs that are part of the open queue. One that ran between two readings while the
        server was idle may only be read now: it ended, on the server's clock, before the last idle reading.
        Without the server's time that cannot be told, and it counts."""
        floor = None
        newest = max((j.ended for j in jobs if j.ended is not None), default=0)
        if server_ms is not None and queue.idle_before is not None and server_ms >= newest - 2000:
            floor = server_ms - (self._clock() - queue.idle_before) * 1000 - 1000   # 1 s: the header's steps
        for job in new:
            if job.outcome == CANCELLED or (floor is not None and job.ended is not None and job.ended < floor):
                continue
            queue.jobs += 1
            if job.outcome == FAILED:
                queue.failed += 1
                self._counted_failed.add(job.id)
            if job.seconds is not None:
                queue.first_start = min(job.started, queue.first_start or job.started)
                queue.last_end = max(job.ended, queue.last_end or job.ended)

    def failure_told(self, job_id: str, phone: bool = False) -> None:
        """A "job failed" message was shown (``phone``: sent as an alert) for this job of the last answer."""
        if self._queue is not None and job_id in self._counted_failed:
            if phone:
                self._queue.phone_told = True
            else:
                self._queue.told = True

    def finished(self) -> QueueSummary | None:
        """The queue that has just finished, once: idle long enough, and the jobs were read since it went
        idle (or that has failed a few times)."""
        queue = self._queue
        if queue is None or not (queue.read_after_idle or queue.tries_after_idle >= POST_IDLE_TRIES):
            return None
        return self.flush()

    def flush(self) -> QueueSummary | None:
        """Right before the launcher stops a server because its queue is done: what is known now."""
        queue = self._queue
        if queue is None or not queue_done(queue, self._clock()):
            return None
        self._queue = None
        seconds = queue.idle_since - queue.started
        # A server found again may have rendered for hours before the first reading: the jobs' own times say so.
        if queue.first_start is not None and 0 < queue.last_end - queue.first_start <= MAX_SPAN_MS:
            seconds = max(seconds, (queue.last_end - queue.first_start) / 1000)
        return QueueSummary(queue.jobs, queue.failed, seconds, queue.told, queue.phone_told)


class FailureLimiter:
    """At most one "job failed" message a minute for each server. The failures held back are told together
    when the minute is over (``due``), unless the run ends first (``forget``)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._last: dict[str, float] = {}               # server id -> when its last message was
        self._held: dict[str, tuple[int, float]] = {}   # server id -> (failures held back, the newest's time)

    def take(self, server_id: str, failed: int) -> int | None:
        """``failed`` new failures. None: no message now. Else how many the message should add to its one."""
        now = self._clock()
        last = self._last.get(server_id)
        if last is not None and now - last < MESSAGE_GAP:
            self._held[server_id] = (self._fresh(server_id, now) + failed, now)
            return None
        self._last[server_id] = now
        more = self._fresh(server_id, now) + failed - 1
        self._held.pop(server_id, None)
        return more

    def due(self, server_id: str) -> int:
        """The held failures to tell now; 0 for none."""
        now = self._clock()
        if server_id not in self._held or now - self._last[server_id] < MESSAGE_GAP:
            return 0
        count = self._fresh(server_id, now)
        del self._held[server_id]
        if count:
            self._last[server_id] = now
        return count

    def forget(self, server_id: str) -> None:
        """Drop what is held: the run has ended, or a "Queue finished" has given the number. The time of
        the last message stays, so a crash restart does not allow one sooner."""
        self._held.pop(server_id, None)

    def _fresh(self, server_id: str, now: float) -> int:
        count, at = self._held.get(server_id, (0, now))
        return count if now - at <= HELD_SECONDS else 0
