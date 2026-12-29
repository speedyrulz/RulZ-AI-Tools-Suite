"""What a job on another machine is doing, as lines that start with ``[mqo] step: `` (docs/CONTRACTS.md defines them).

Everything here only looks and prints. Nothing may fail, delay or decide a run: a look that goes wrong gives no line, and
no look goes on after the copy it belongs to.
"""
import contextlib
import os
import re
import subprocess
import threading
import time

STEP = "[mqo] step: "
EVERY_S = 10  # at most one line of a copy per this long
LOOK_S = 20  # one question to the machine during a copy
QUIET_S = 120  # nothing new for this long: say that the machine still answers
TAIL_LINES = 200  # how much of the machine's log one look reads
STATUS = ("starting", "running", "complete", "failed", "capped", "stopped", "waiting")
_BAR = re.compile(r"\d+%\|")  # a progress bar (tqdm): only the last of a row is worth a line


def plain(text, limit=200):
    """Text from outside (a file name, what vast.ai says) as a part of one line. It cannot start a new line and does not
    look like a line of this program to whoever reads the log."""
    text = "".join(c if c.isprintable() else " " for c in str(text or ""))
    return " ".join(text.split()).replace("[mqo", "(mqo")[:limit]


def step(text):
    """Print one step line. A closed output is no reason to stop."""
    with contextlib.suppress(Exception):
        print(STEP + text, flush=True)


def step_soon(text, wait=1.0):
    """Like :func:`step`, for just before something that must happen: an output nobody reads any more can block a print
    for good, so the print gets a thread of its own and is waited for only briefly."""
    with contextlib.suppress(Exception):
        say = threading.Thread(target=step, args=(text,), daemon=True, name="mqo-say")
        say.start()
        say.join(wait)


def file_bytes(path):
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def folder_bytes(path):
    """The size of what is in a folder by now. Each file is asked itself: on Windows a folder's own list is behind while
    a file is being written."""
    total = 0
    for folder, _, names in os.walk(path):
        for name in names:
            total += file_bytes(os.path.join(folder, name))
    return total


def read_bytes(process):
    """How much a running program has read so far, None when the system does not say. For scp that is, but for very
    little, how much of the file it has sent."""
    try:
        if os.name != "nt":
            with open(f"/proc/{process.pid}/io", encoding="ascii") as stream:
                return next(int(line.split()[1]) for line in stream if line.startswith("rchar:"))
        import ctypes
        from ctypes import wintypes

        counters = (ctypes.c_ulonglong * 6)()  # IO_COUNTERS; the fourth is the bytes read
        ask = ctypes.WinDLL("kernel32").GetProcessIoCounters
        ask.argtypes = (wintypes.HANDLE, ctypes.c_void_p)
        return int(counters[3]) if ask(int(process._handle), ctypes.byref(counters)) else None
    except Exception:  # noqa: BLE001 - it is only a progress line
        return None


def upload_line(n, total, name, done, size):
    return f"upload {n}/{total} {plain(name)} {min(done, size)}/{size} bytes"


def copy_line(what, done, size=None):
    return f"copy {what} {done if size is None else min(done, size)}/{'?' if size is None else size} bytes"


class Watch:
    """``with Watch(look): copy()`` prints ``look(watch)`` about every EVERY_S seconds while the copy runs.

    The looking is done by a thread of its own, on the real clock. ``run`` asks the machine something for it; that ssh
    is ended the moment the copy is over, however that ended, and nothing waits for an answer."""

    def __init__(self, look):
        self.look, self.over, self.lock, self.process = look, threading.Event(), threading.Lock(), None

    def __enter__(self):
        with contextlib.suppress(Exception):
            threading.Thread(target=self._loop, daemon=True, name="mqo-progress").start()
        return self

    def __exit__(self, *_exc):
        self.over.set()
        held = self.lock.acquire(timeout=1)  # held only while an ssh is being started or a line is printed
        try:
            if self.process is not None:
                self.process.kill()
        except OSError:
            pass
        finally:
            if held:
                self.lock.release()
        return False

    def _loop(self):
        while not self.over.wait(EVERY_S):
            try:
                line = self.look(self)
            except Exception:  # noqa: BLE001 - no line this time
                continue
            with self.lock:
                if line and not self.over.is_set():
                    step(line)

    def run(self, args):
        """What a command printed, or None: it failed, took too long, or the copy is over."""
        apart = {"creationflags": 0x08000000} if os.name == "nt" else {}  # CREATE_NO_WINDOW
        with self.lock:
            if self.over.is_set():
                return None
            self.process = process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                      stderr=subprocess.DEVNULL, **apart)
            if self.over.is_set():  # the copy ended while the ssh was being started
                process.kill()
        try:
            out = process.communicate(timeout=LOOK_S)[0]
        except subprocess.TimeoutExpired:
            process.kill()
            return None
        finally:
            with self.lock:
                self.process = None
        return out.decode("utf-8", "replace") if process.returncode == 0 else None

    def number(self, args):
        """The first number a command printed on its last line, or None."""
        lines = (self.run(args) or "").split("\n")
        found = next((re.match(r"\s*(\d+)\b", line) for line in reversed(lines) if line.strip()), None)
        return int(found.group(1)) if found else None


class Follower:
    """Prints what is new in the machine's log. Every look reads the end of the log again, so most of it was printed
    before. The status word is printed when it changes."""

    def __init__(self):
        self.status, self.lines, self.partial = None, [], ""
        self.since, self.beats = None, 0

    def show(self, status, tail):
        """One answer of the machine: its status word ('' when there is none yet) and the end of its log."""
        now = time.monotonic()
        lines = re.split(r"\r\n|\n|\r", tail or "")
        partial = lines.pop()  # '' after a finished line
        old = self.lines
        for n in range(min(len(old), len(lines)), 0, -1):  # the end of the old lines is the start of the new ones
            if old[-n:] == lines[:n]:
                break
        else:
            n = 0
        new = lines[n:]
        if new and self.partial and new[0] == self.partial:  # printed before its line end came
            del new[0]
        if partial and partial != self.partial:
            new.append(partial)
        if lines:
            self.lines = lines
        self.partial = partial
        new = [line for i, line in enumerate(new)
               if not (_BAR.search(line) and i + 1 < len(new) and _BAR.search(new[i + 1]))]
        if status and status != self.status:
            new.insert(0, status)
            self.status = status
        if new:
            with contextlib.suppress(OSError, ValueError):  # a closed output must not end a run that may be complete
                print("\n".join(new), flush=True)
            self.since, self.beats = now, 0
            return
        if self.since is None:
            self.since = now
        quiet = now - self.since
        if quiet >= QUIET_S * (self.beats + 1):
            self.beats = int(quiet // QUIET_S)
            step(f"the machine answers; nothing new from the job for {int(quiet // 60)} minutes")
