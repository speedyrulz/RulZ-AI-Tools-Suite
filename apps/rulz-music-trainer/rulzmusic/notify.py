# Copied from rulztrainer 4.22.0 rulztrainer/notify.py
# Adapted for RulZ Music Trainer: text only, music event kinds, MT state home
"""Notifications: a run finishing, failing or being stopped, Fleet (vast.ai) events, everything being done and a
power-action countdown can send a short text message to ntfy, a Discord webhook or a generic JSON webhook.

Standard library only. The settings are their own file (the WebUI's <app folder>/.webui_notify.json). A channel's URL
is a secret: it is never printed or logged in full (mask()), and only http:// or https:// URLs are accepted."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

CHANNEL_KINDS = {"ntfy": "ntfy", "discord": "Discord webhook", "webhook": "Generic JSON webhook"}

# MT: what a channel can be told about. One name per kind: the Fleet's and this PC's "run_failed" are one entry (a
# Fleet event carries "source": "fleet", which only changes its wording). GROUPS says where the settings page shows each.
LOCAL_KINDS = {  # MT: this PC (queue_empty became all_done; after_queue is new)
    "run_finished": "A run on this PC finished",
    "run_failed": "A run failed (on this PC or on a vast.ai instance)",
    "run_stopped": "A run on this PC was stopped",
    "all_done": "Everything has finished (nothing is running or waiting)",
    "after_queue": "A sleep, hibernate, shut-down or command countdown started",
}
FLEET_KINDS = {  # MT: no fleet_ prefix, no run_continued
    "run_done": "A vast.ai run finished",
    "run_lost": "A vast.ai run was lost",
    "dispatch_failed": "A vast.ai run could not be started",
    "instance_down": "A vast.ai instance went down",
    "watch": "A watch you set went off",
    "send_alert": "A send to vast.ai needs you",
}
SPEND_KINDS = {
    "budget": "vast.ai spend passed your daily budget",
    "credit_low": "vast.ai credit is running low",
}
GROUPS = {"This PC": list(LOCAL_KINDS), "Fleet": list(FLEET_KINDS), "Spend": list(SPEND_KINDS)}  # MT
EVENT_LABELS = {**LOCAL_KINDS, **FLEET_KINDS, **SPEND_KINDS}
DEFAULT_EVENTS = ["run_finished", "run_failed", "all_done", "after_queue", "run_done", "run_lost", "watch", "budget",
                  "credit_low"]  # MT

RETRIES = 2  # after the first try
DISCORD_LIMIT = 1900  # Discord refuses a message over 2000 characters
# MT: the event fields a JSON webhook gets (plain values only): never folders, paths or nested data
WEBHOOK_FIELDS = ("kind", "source", "run", "job", "instance", "step", "metric", "op", "value", "actual", "action",
                  "seconds", "state", "scope", "time")
USER_AGENT = "RulZ-Music-Trainer"  # MT: Discord refuses urllib's own ("Python-urllib/3.x") with a 403
URL_NOTE = "The URL must start with http:// or https://."  # MT
URL_SPACE_NOTE = "The URL must not contain spaces."  # MT
URL_LOGIN_NOTE = "The URL must not hold a user name or password (user:password@...): it cannot be sent to."  # MT
MOVED_NOTE = ("The service answered HTTP {code}: this address has moved, so nothing was posted. Use the address it moved to "
              "(often the same one with https:// instead of http://).")  # MT
URL_PORT_NOTE = "The URL's port is not a valid number."  # MT


# ---- secrets

def mask(url: str) -> str:
    """A URL for the screen or a log: scheme and host, then an ellipsis for the rest (the path and token are the secret)."""
    try:
        parts = urlsplit(str(url or "").strip())
    except ValueError:
        return "…" if url else ""
    if not parts.scheme or not parts.netloc:
        return "…" if url else ""
    host = parts.hostname or ""
    try:
        port = parts.port
    except ValueError:  # MT: https://example.com:bad/token: no port shown, the path still hidden
        port = None
    if port:
        host += f":{port}"
    rest = parts.path.strip("/") or parts.query
    return f"{parts.scheme}://{host}" + ("/…" if rest else "")


def _redact(text: str, url: str) -> str:
    out = str(text)
    if url:
        out = out.replace(url, mask(url))
        parts = urlsplit(url)  # MT: http.client's errors quote only the path and query
        for secret in (f"{parts.path}?{parts.query}" if parts.query else "", parts.path):
            if len(secret) > 1:
                out = out.replace(secret, "/…")
    return out


def url_problem(url: str) -> str:
    """MT: "" when the URL may be saved or used (empty is allowed: an unfinished channel); else a plain sentence."""
    url = str(url or "").strip()
    if not url:
        return ""
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return URL_SPACE_NOTE
    try:
        parts = urlsplit(url)
    except ValueError:
        return URL_NOTE
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return URL_NOTE
    if "@" in parts.netloc:  # urllib cannot send to it, and its error would quote the password
        return URL_LOGIN_NOTE
    try:
        parts.port
    except ValueError:  # MT: a port that is not a number in 0..65535
        return URL_PORT_NOTE
    return ""


# ---- settings

def new_channel(kind: str = "ntfy") -> dict:
    return {"id": uuid.uuid4().hex[:8], "kind": kind if kind in CHANNEL_KINDS else "ntfy", "url": "",
            "enabled": True, "events": list(DEFAULT_EVENTS)}  # MT: no "pictures"


def _clean_channel(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("kind") if raw.get("kind") in CHANNEL_KINDS else "ntfy"
    events = raw.get("events")
    events = [e for e in events if e in EVENT_LABELS] if isinstance(events, list) else list(DEFAULT_EVENTS)
    return {"id": str(raw.get("id") or uuid.uuid4().hex[:8]), "kind": kind, "url": str(raw.get("url") or "").strip(),
            "enabled": bool(raw.get("enabled", True)), "events": list(dict.fromkeys(events))}


def normalize(data) -> dict:
    out = {"channels": []}  # MT: no fleet_cursor_owner
    if not isinstance(data, dict):
        return out
    seen = set()
    for raw in data.get("channels") if isinstance(data.get("channels"), list) else []:
        ch = _clean_channel(raw)
        if ch is not None and ch["id"] not in seen:
            seen.add(ch["id"])
            out["channels"].append(ch)
    return out


def load(path) -> dict:
    """The saved notification settings; a missing or damaged file reads as no channels. MT: the whole file is the
    settings (it is the WebUI's own .webui_notify.json)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return normalize(None)
    return normalize(data)


def save(path, data: dict) -> None:
    """Write the settings whole or not at all (temporary file, then os.replace). MT: raises ValueError with a plain
    sentence when a channel's URL is not http:// or https://; OSError when the file cannot be written."""
    clean = normalize(data)
    for ch in clean["channels"]:
        if url_problem(ch["url"]):
            raise ValueError(f"{url_problem(ch['url'])} ({CHANNEL_KINDS[ch['kind']]})")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


# ---- the words

# MT: a folder name may hold spaces (C:\Users\John Smith\...) and an error's text may double the backslashes. The second
# form is a slash inside a word or an address ("a/b/c"), where a space ends the name.
_PATH = re.compile(r"(?:[A-Za-z]:(?:\\+|/(?!/))|\\\\+|(?<![\w/\\.:])/)"
                   r"(?:(?:[^\s\"'\\/]+|[^\s\"'\\/:*?<>|][^\"'\\/\r\n:*?<>|]*)[\\/]+)+([^\s\"'\\/]*)"
                   r"|/(?:[^\s\"'\\/]+[\\/])+([^\s\"'\\/]*)")

# MT: metrics a Fleet watch can name (rulz_fleet.py METRICS), in plain words
METRIC_WORDS = {
    "drift": "style drift", "held_out": "held-out similarity", "wer_change": "lyric WER change",
    "pq": "audio quality (PQ)", "flagged": "memorization flags",
    "loss": "loss", "avg_loss": "average loss", "step": "step", "steps": "total steps",
    "eta_seconds": "time left (seconds)", "peak_vram_gb": "peak GPU memory (GB)",
    "disk_free_gb": "free disk space (GB)", "gpu_temp": "GPU temperature (C)", "gpu_util": "GPU use (%)",
    "gpu_mem_mb": "GPU memory in use (MB)",
}
ACTION_WORDS = {"sleep": "go to sleep", "hibernate": "hibernate", "shutdown": "shut down",
                "command": "run your command"}  # MT


def _plain(text) -> str:
    """A line with every folder path cut down to its last name (no local paths leave this PC)."""
    return _PATH.sub(lambda m: m.group(1) or m.group(2) or "", str(text or "")).strip()


def _step(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return ""


def _num(value) -> str:  # MT
    try:
        return f"{float(value):,.6g}"
    except (TypeError, ValueError):
        return _plain(value)


def _rented(event: dict) -> str:  # MT
    """" N of this app's instances are still rented ($X.XX/h)." or "" (rented is (n, dollars_per_hour), tuple or list)."""
    rented = event.get("rented")
    try:
        n, per_hour = int(rented[0]), float(rented[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return ""
    if n <= 0:
        return ""
    return f" {n} of this app's instances {'is' if n == 1 else 'are'} still rented (${per_hour:.2f}/h)."


def _watch_text(event: dict) -> str:  # MT
    metric = str(event.get("metric") or "")
    words = METRIC_WORDS.get(metric) or metric.replace("_", " ") or "a value"
    went = "went below" if event.get("op") == "below" else "went above"
    text = f"A watch went off: {words} {went} {_num(event.get('value'))} (now {_num(event.get('actual'))})"
    job = _plain(event.get("job"))
    step = _step(event.get("step"))
    inst = event.get("instance")
    if job:
        text += f" on run {job}"
    if step:
        text += f" at step {step}"
    if inst not in (None, ""):
        text += f", instance {inst}" if (job or step) else f" on instance {inst}"
    text += "."
    note = _plain(event.get("note"))
    return text + (f" Note: {note}" if note else "")


def _race_text(event: dict) -> str:  # MT
    parts = []
    for r in event.get("runs") or []:
        if isinstance(r, dict):
            parts.append(f"{_plain(r.get('run')) or '(no name)'}: {_plain(r.get('result')) or 'unknown'}")
    return "; ".join(parts)


def message(event: dict) -> tuple[str, str]:
    """(title, text) for an event: plain sentences with run names, steps and instance numbers, no paths."""
    kind = str(event.get("kind") or "")
    fleet = event.get("source") == "fleet"
    job = _plain(event.get("job") if fleet else (event.get("run") or event.get("job"))) or "(no run name)"
    step = _step(event.get("step"))
    at = f" at step {step}" if step else ""
    inst = event.get("instance")
    on = f" on instance {inst}" if inst not in (None, "") else ""
    extra = _plain(event.get("message"))
    if kind == "budget":
        return "Daily budget passed", (f"Your whole vast.ai account has spent about ${float(event.get('spent') or 0):.2f} "
                                       f"today, over your daily budget of ${float(event.get('limit') or 0):.2f}.")
    if kind == "credit_low":
        return "vast.ai credit low", (f"Your whole vast.ai account has credit for about "
                                      f"{float(event.get('hours_left') or 0):.1f} more hours, under the "
                                      f"{float(event.get('limit') or 0):g} hours you set.")
    if kind == "test":
        return "Test message", "This is a test message from RulZ Music Trainer."
    if kind == "all_done":
        return "All done", ("Everything has finished: no run, send, download or render is going or waiting."
                            + _rented(event))
    if kind == "after_queue":
        verb = ACTION_WORDS.get(str(event.get("action") or ""), "do your chosen action")
        try:
            seconds = f" in {int(event.get('seconds'))} seconds"
        except (TypeError, ValueError):
            seconds = " soon"
        return "Countdown started", (f"Everything has finished. This PC will {verb}{seconds} unless you cancel it on "
                                     f"the Monitor." + _rented(event))
    if not fleet:
        names = {"run_finished": ("Run finished", "finished"), "run_failed": ("Run failed", "failed"),
                 "run_stopped": ("Run stopped", "was stopped")}
        if kind in names:
            title, verb = names[kind]
            if event.get("runs"):  # MT: a race is one message for all its runs
                detail = _race_text(event)
                return f"Race {title.split()[1]}", f"Race {job} {verb}" + (f". Runs: {detail}" if detail else "") + "."
            detail = _plain(event.get("detail"))
            more = f" ({detail})" if detail and detail.lower() not in ("done", "finished", "failed", "stopped", kind) else ""
            return title, f"Run {job} {verb}{at}{more}."
        return "RulZ Music Trainer", extra or kind.replace("_", " ")
    if kind == "run_done":
        return "Run finished", f"Run {job}{on} finished{at}."
    if kind == "run_failed":
        return "Run failed", f"Run {job}{on} failed{at}."
    if kind == "run_lost":
        return "Run lost", f"Run {job}{on} was lost."
    if kind == "run_ended":
        return "Run ended early", f"Run {job}{on} ended early{at}."
    if kind == "dispatch_failed":
        return "Run not started", f"Run {job} could not be started{on}" + (f": {extra}." if extra else ".")
    if kind == "instance_down":
        return "Instance down", f"Instance {inst} is down." if inst not in (None, "") else "An instance is down."
    if kind == "watch":
        return "Watch went off", _watch_text(event)
    if kind == "send_alert":
        return "Send needs you", extra or "A send to vast.ai needs your attention."
    return "RulZ Music Trainer", extra or kind.replace("_", " ")


def event_key(event: dict) -> str:
    """The key a channel's events list uses for this event. MT: the kind itself."""
    return str(event.get("kind") or "")


# ---- sending

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib follows a 301 or 302 with a GET without the message, and the page there answers 200. For an address that
    moved (301, or a 302 to the same path) that is refused, so it is not taken for a message sent. A 303, or a 302 to
    another path, is how some webhooks answer after they took the message: followed."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if code == 301 or (code == 302 and old.path.rstrip("/") == new.path.rstrip("/")):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_url(req, timeout: float = 10):
    return urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout)


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def _request(channel: dict, title: str, text: str, event: dict | None) -> urllib.request.Request:
    url, kind = channel["url"], channel["kind"]
    if kind == "ntfy":
        return urllib.request.Request(url, data=text.encode("utf-8"), method="POST",
                                      headers={"Title": _ascii(title), "Content-Type": "text/plain; charset=utf-8",
                                               "User-Agent": USER_AGENT})
    if kind == "discord":
        body = {"content": f"**{title}**\n{text}"[:DISCORD_LIMIT]}
    else:
        # MT: only plain fields leave this PC (no folders, paths, nested data or free texts beyond title/text)
        shown = {k: v for k, v in (event or {}).items()
                 if k in WEBHOOK_FIELDS and (v is None or isinstance(v, (str, int, float, bool)))}
        body = {"title": title, "text": text, "event": shown}
    return urllib.request.Request(url, data=json.dumps(body, default=str).encode("utf-8"), method="POST",
                                  headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})


def send(channel: dict, title: str, text: str, opener: Callable = open_url,
         timeout: float = 10, event: dict | None = None, sleep: Callable = time.sleep) -> tuple[bool, str]:
    """Post one text message to a channel. Retries twice on a network error, never raises, returns (ok, error text).
    The error text never holds the URL. MT: no pictures; a URL that is not http:// or https:// is refused."""
    try:
        url = str(channel.get("url") or "").strip()
        if not url:
            return False, "This channel has no URL."
        if url_problem(url):
            return False, url_problem(url)
        channel = {**channel, "url": url,
                   "kind": channel.get("kind") if channel.get("kind") in CHANNEL_KINDS else "ntfy"}
    except Exception:  # noqa: BLE001  (never raises)
        return False, "This channel could not be read."
    last = ""
    for attempt in range(RETRIES + 1):
        try:
            req = _request(channel, title, text, event)
            resp = opener(req, timeout=timeout)
            try:
                status = int(getattr(resp, "status", None) or getattr(resp, "code", None) or 200)
            finally:
                with contextlib.suppress(Exception):
                    resp.close()
            if status < 400:
                return True, ""
            last = f"The service answered HTTP {status}."
            if status < 500 and status != 429:
                return False, last  # a wrong URL or a refusal does not get better by asking again
        except urllib.error.HTTPError as e:
            last = MOVED_NOTE.format(code=e.code) if 300 <= e.code < 400 else f"The service answered HTTP {e.code}."
            if e.code < 500 and e.code != 429:
                return False, last
        except Exception as e:  # noqa: BLE001  (never raises)
            reason = getattr(e, "reason", None) or str(e) or type(e).__name__
            last = _redact(f"{type(e).__name__}: {reason}", url)
        if attempt < RETRIES:
            with contextlib.suppress(Exception):
                sleep(0.5 * (attempt + 1))
    return False, last


class Notifier:
    """Sends events to the channels that asked for them, each send in its own daemon thread. MT: it reads the settings
    file itself, every time (the Settings page may have changed it); a callable returning the normalized settings is
    accepted instead of a path. The last error per channel id is kept for the settings page."""

    def __init__(self, settings_path, opener: Callable = open_url, threaded: bool = True,
                 sleep: Callable = time.sleep):
        if callable(settings_path):
            self.get_settings = settings_path
        else:
            self.get_settings = lambda: load(settings_path)
        self.opener, self.threaded, self.sleep = opener, threaded, sleep
        self._lock = threading.Lock()
        self._errors: dict[str, str] = {}
        self._threads: list[threading.Thread] = []

    def channels_for(self, event: dict) -> list[dict]:
        key = event_key(event)
        return [c for c in self.get_settings().get("channels", []) if c.get("enabled") and key in c.get("events", [])]

    def _deliver(self, channel: dict, title: str, text: str, event: dict, quiet: bool = False) -> tuple[bool, str]:
        ok, err = send(channel, title, text, opener=self.opener, event=event, sleep=self.sleep)
        with self._lock:
            if ok:
                self._errors.pop(channel.get("id", ""), None)
            else:
                self._errors[channel.get("id", "")] = err
        if not ok and not quiet:  # MT: one redacted line; the URL itself is never logged
            with contextlib.suppress(Exception):
                log.warning("Notification to the %s channel %s failed: %s", channel.get("kind"), channel.get("id"),
                            _redact(err, str(channel.get("url") or "")))
        return ok, err

    def post(self, event: dict) -> list[str]:
        """Send an event to every channel that wants it. Returns the ids it went to. Never raises."""
        try:
            targets = self.channels_for(event)
            if not targets:
                return []
            title, text = message(event)
        except Exception:  # noqa: BLE001
            return []
        sent = []
        for ch in targets:
            try:
                if self.threaded:
                    t = threading.Thread(target=self._deliver, args=(ch, title, text, event), daemon=True,
                                         name="rulz-notify")
                    with self._lock:
                        self._threads = [x for x in self._threads if x.is_alive()] + [t]
                    t.start()
                else:
                    self._deliver(ch, title, text, event)
                sent.append(ch["id"])
            except Exception:  # noqa: BLE001
                continue
        return sent

    def send_test(self, channel: dict) -> tuple[bool, str]:
        """A test message to one channel (Send a test), whether or not it is enabled. Blocks. Never raises."""
        event = {"kind": "test", "source": "local"}
        title, text = message(event)
        try:
            return self._deliver(_clean_channel(channel) or {}, title, text, event, quiet=True)
        except Exception:  # noqa: BLE001
            return False, "The test could not be sent."

    def last_errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)

    def join(self, timeout: float = 5.0) -> None:
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout)


# ---- Fleet events

class _FileLock:  # MT: a small copy of train_queue.QueueLock, so this module needs nothing but the standard library
    """Re-entrant across this process's threads and exclusive across processes (the OS drops it if the holder dies)."""

    def __init__(self, path: Path):
        self.path = path
        self.threads = threading.RLock()
        self.depth = 0
        self.file = None

    def _lock(self) -> None:
        for _ in range(6):  # give up after about a minute: go on without the lock
            try:
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(self.file.fileno(), msvcrt.LK_LOCK, 1)  # waits 10 s
                else:
                    import fcntl

                    fcntl.flock(self.file, fcntl.LOCK_EX)
                return
            except OSError:
                continue

    def __enter__(self):
        self.threads.acquire()
        self.depth += 1
        if self.depth == 1:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.file = open(self.path, "a+b")  # noqa: SIM115
                self._lock()
            except OSError:
                self.file = None
        return self

    def __exit__(self, *exc):
        self.depth -= 1
        if self.depth == 0 and self.file is not None:
            self.file.close()  # releases the lock
            self.file = None
        self.threads.release()


def default_fleet_home() -> Path:  # MT: the music app's own state home, never RulZ AI Trainer's
    folder = str(Path(__file__).resolve().parents[1] / "scripts" / "vast")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import music_identity  # noqa: PLC0415 - a script beside the bridge, not a package

    return music_identity.state_home() / "fleet"


class FleetEventReader:
    """New lines of <fleet_home>/events.jsonl behind a cursor kept in <fleet_home>/notify_cursor.json, read and moved
    under notify.lock, so two processes never send the same event. With no cursor yet it starts at the last event:
    history is not replayed. MT: fleet_home defaults to <state home>/fleet. A second reader with its own cursor_name
    and lock_name (the job notes' one, jobnotes.py) keeps its own place and never moves this one's."""

    def __init__(self, fleet_home=None, cursor_name: str = "notify_cursor.json", lock_name: str = "notify.lock"):
        self.home = Path(fleet_home) if fleet_home is not None else default_fleet_home()
        self.events_file = self.home / "events.jsonl"
        self.cursor_file = self.home / cursor_name
        self.lock = _FileLock(self.home / lock_name)
        self._seen_stat = None

    def _events(self) -> list[dict]:
        try:
            lines = self.events_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and isinstance(entry.get("seq"), int):
                out.append(entry)
        return out

    def _cursor(self) -> int | None:
        try:
            data = json.loads(self.cursor_file.read_text(encoding="utf-8"))
            return int(data["seq"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _set_cursor(self, seq: int) -> None:
        tmp = self.cursor_file.with_name(f"{self.cursor_file.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps({"seq": int(seq)}) + "\n", encoding="utf-8")
            os.replace(tmp, self.cursor_file)
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()

    def poll(self) -> list[dict]:
        """The events since the last poll (any process), oldest first, each with "source": "fleet". Never raises."""
        try:
            st = self.events_file.stat()
            stamp = (st.st_size, st.st_mtime_ns)
        except OSError:
            stamp = None
        if stamp is not None and stamp == self._seen_stat and self.cursor_file.exists():
            return []  # the file has not changed since a poll that left the cursor at its end
        try:
            with self.lock:
                events = self._events()
                last = max((e["seq"] for e in events), default=0)
                cursor = self._cursor()
                if cursor is None or cursor > last:  # first run (or an events file started again): no replay
                    self._set_cursor(last)
                    self._seen_stat = stamp
                    return []
                new = [{**e, "source": "fleet"} for e in events if e["seq"] > cursor]
                if new:
                    self._set_cursor(last)
                self._seen_stat = stamp
                return new
        except Exception:  # noqa: BLE001
            return []
