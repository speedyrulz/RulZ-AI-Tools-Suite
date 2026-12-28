"""What several route modules need alike: the checks of a request's body, a number that is one, and the store that keeps
a plan until its confirm."""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import OrderedDict

from .security import ApiError


def as_dict(body) -> dict:
    if not isinstance(body, dict):
        raise ApiError(400, "bad_request", "The body must be a JSON object.")
    return body


def need_confirm(body: dict, what: str) -> None:
    if body.get("confirm") is not True:
        raise ApiError(400, "bad_request", f"Send {{\"confirm\": true}} to {what}.")


def num(value):
    """The number as it is, None for anything else (true and false, a text, nan and infinity too)."""
    try:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        ok = False
    return value if ok else None


def num_float(value) -> float | None:
    """num() as a float."""
    n = num(value)
    return None if n is None else float(n)


class PlanStore:
    """Plans kept for their confirm. Bounded in number and age. A subclass's put() says what a plan holds and its hash."""

    def __init__(self, cap: int = 16, keep_for: float = 1800.0, clock=time.time):
        self._lock = threading.Lock()
        self._plans: OrderedDict[str, dict] = OrderedDict()
        self.cap, self.keep_for, self.clock = cap, keep_for, clock

    def _expire(self) -> None:
        now = self.clock()
        for pid in [p for p, v in self._plans.items() if now - v["at"] > self.keep_for]:
            del self._plans[pid]

    def _keep(self, plan: dict, digest: str) -> tuple[str, str]:
        pid = uuid.uuid4().hex[:16]
        with self._lock:
            self._expire()
            self._plans[pid] = {**plan, "hash": digest, "at": self.clock()}
            while len(self._plans) > self.cap:
                self._plans.popitem(last=False)
        return pid, digest

    def get(self, pid) -> dict | None:
        with self._lock:
            self._expire()
            return self._plans.get(pid) if isinstance(pid, str) else None

    def drop(self, pid) -> None:
        with self._lock:
            self._plans.pop(pid, None)
