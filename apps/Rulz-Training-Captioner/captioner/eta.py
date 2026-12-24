"""How long a captioning run still takes, from the progress it reports. No Qt: the caller passes counts, and times
in tests."""
import time
from collections import deque

WINDOW = 180.0     # seconds of history the speed is taken from: it follows a change of speed without jumping about
KEEP = 6           # this many rises are kept however old, so a slow model is not judged by one caption
MIN_SPAN = 5.0     # parallel servers answer in bursts: nothing is told from less time than this
STALL = 300.0      # nothing new for this long (and for 5 usual gaps): no estimate is better than a wrong one


class Eta:
    """`start(total)` once per run, `update(done)` on every progress, `text(done)` for what to show."""

    def __init__(self):
        self.start(0)

    def start(self, total):
        self.total = total
        self._done = None        # the last count seen
        self._rises = deque()    # (time, count) of each time the count rose

    def update(self, done, now=None):
        """The first count seen is only where things stand, and the clock starts at the first rise after it: loading
        the model and captions that were already there take no part in the speed."""
        now = time.monotonic() if now is None else now
        if self._done is not None and done < self._done:  # counted again from lower: what was measured is void
            self._rises.clear()
        elif self._done is not None and done > self._done:
            self._rises.append((now, done))
            while len(self._rises) > KEEP and self._rises[1][0] <= now - WINDOW:
                self._rises.popleft()
        self._done = done

    def text(self, done, now=None):
        """E.g. "12 a minute, about 38 min left", or "" when it can't be told."""
        now = time.monotonic() if now is None else now
        left = self.total - done
        if left <= 0 or len(self._rises) < 3:  # the first rise and two after it
            return ""
        (first_t, first), (last_t, last) = self._rises[0], self._rises[-1]
        span = last_t - first_t
        if span < MIN_SPAN:
            return ""
        gap = span / (len(self._rises) - 1)
        idle = now - last_t
        if idle > max(STALL, 5 * gap):
            return ""
        rate = (last - first) / (span + max(0.0, idle - gap))  # overdue time counts, so a stall raises the estimate
        return f"{_speed(rate)}, {_left(left / rate)}"


def _speed(rate):
    if rate * 60 >= 0.95:
        return f"{max(1, round(rate * 60)):,} a minute"
    return f"{max(1, round(rate * 3600)):,} an hour"


def _left(seconds):
    if seconds < 60:
        return "less than a minute left"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min left"
    hours, minutes = divmod(round(minutes, -1) if minutes < 600 else round(minutes / 60) * 60, 60)
    return f"about {hours:,} h {minutes} min left" if minutes else f"about {hours:,} h left"
