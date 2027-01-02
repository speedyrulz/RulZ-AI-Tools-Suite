"""Notifications: a run finishing, failing or being stopped, Fleet (vast.ai) events and the queue running empty can
send a message to ntfy, a Discord webhook or a generic JSON webhook. A channel that ticks them also gets a small
picture and a link with the end of a run (notify_media.py); with neither, a request holds the words alone.

Standard library only (scripts/vast/ import it too). The settings live in the app root's .rulz_settings.json under the
"notify" key; every other key of that file is kept when this module writes. A channel's URL is a secret: it is
never printed or logged in full (mask())."""
from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from rulztrainer.train_queue import QueueLock, read_for_write, read_object, replace_file  # standard library only

CHANNEL_KINDS = {"ntfy": "ntfy", "discord": "Discord webhook", "webhook": "Generic JSON webhook"}

# What a channel can be told about. A Fleet event's key is "fleet_" + its kind, so "run_failed" (this PC) and
# "fleet_run_failed" (a vast.ai instance) are two choices.
LOCAL_KINDS = {
    "run_finished": "A run on this PC finished",
    "run_failed": "A run on this PC failed",
    "run_stopped": "A run on this PC was stopped",
    "run_slow": "A run on this PC is getting slower",
    "queue_empty": "The queue is empty",
    "queue_paused": "The queue paused: a run could not start",
    "autostop_failed": "A vast.ai instance could not stop itself after its runs",
    "test_finished": "An automatic LoRA test finished (names the winner)",
    "test_failed": "An automatic LoRA test failed or could not start",
}
FLEET_KINDS = {
    "fleet_run_done": "A vast.ai run finished",
    "fleet_run_failed": "A vast.ai run failed",
    "fleet_run_lost": "A vast.ai run was lost",
    "fleet_run_continued": "A vast.ai run was continued after an interruption",
    "fleet_dispatch_failed": "A vast.ai run could not be started",
    "fleet_instance_down": "A vast.ai instance went down",
    "fleet_watch": "A watch you set went off",
    "fleet_send_alert": "A send to vast.ai needs you",
}
SPEND_KINDS = {
    "budget": "vast.ai spend passed your daily budget",
    "credit_low": "vast.ai credit is running low",
}
EVENT_LABELS = {**LOCAL_KINDS, **FLEET_KINDS, **SPEND_KINDS}
DEFAULT_EVENTS = ["run_finished", "run_failed", "fleet_run_done", "fleet_run_failed", "fleet_run_lost",
                  "fleet_send_alert", "queue_empty", "fleet_watch", "budget", "credit_low", "test_finished", "test_failed",
                  "queue_paused", "autostop_failed"]

DEFAULTS = {"channels": [], "fleet_cursor_owner": ""}
RETRIES = 2  # after the first try
_settings_lock = threading.RLock()  # held while the settings file is read, changed and written
DISCORD_LIMIT = 1900  # Discord refuses a message over 2000 characters
PICTURE_TIMEOUT = 30  # an upload of up to 1 MB needs longer than a line of text
RETRY_AFTER_CAP = 30.0  # the longest wait a service's Retry-After gets


# ---- secrets

def mask(url: str) -> str:
    """A URL for the screen: scheme and host, then an ellipsis for the rest (the path and token are the secret)."""
    try:
        parts = urlsplit(str(url or "").strip())
        port = parts.port  # (raises for a port that is no number)
    except ValueError:
        return "…" if url else ""
    if not parts.scheme or not parts.netloc:
        return "…" if url else ""
    host = parts.hostname or ""
    if port:
        host += f":{port}"
    rest = parts.path.strip("/") or parts.query
    return f"{parts.scheme}://{host}" + ("/…" if rest else "")


def _redact(text: str, url: str) -> str:
    out = str(text)
    if url:
        out = out.replace(url, mask(url))
    return out


# ---- settings

def new_channel(kind: str = "ntfy") -> dict:
    return {"id": uuid.uuid4().hex[:8], "kind": kind if kind in CHANNEL_KINDS else "ntfy", "url": "",
            "enabled": True, "events": list(DEFAULT_EVENTS), "send_pictures": False, "link": False}


def _clean_channel(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("kind") if raw.get("kind") in CHANNEL_KINDS else "ntfy"
    events = raw.get("events")
    events = [e for e in events if e in EVENT_LABELS] if isinstance(events, list) else list(DEFAULT_EVENTS)
    return {"id": str(raw.get("id") or uuid.uuid4().hex[:8]), "kind": kind, "url": str(raw.get("url") or "").strip(),
            "enabled": bool(raw.get("enabled", True)), "events": list(dict.fromkeys(events)),
            # only a real true turns them on. The old "pictures" key did nothing and is dropped, never read: a tick made
            # while it did nothing must not start uploads
            "send_pictures": raw.get("send_pictures") is True, "link": raw.get("link") is True}


def normalize(data) -> dict:
    out = {"channels": [], "fleet_cursor_owner": ""}
    if not isinstance(data, dict):
        return out
    seen = set()
    for raw in data.get("channels") if isinstance(data.get("channels"), list) else []:
        ch = _clean_channel(raw)
        if ch is not None and ch["id"] not in seen:
            seen.add(ch["id"])
            out["channels"].append(ch)
    out["fleet_cursor_owner"] = str(data.get("fleet_cursor_owner") or "")
    return out


def read_key(path, key: str):
    """One key of the settings file; None when the file is missing, broken or has no such key."""
    try:
        return read_object(Path(path)).get(key)
    except (OSError, ValueError):
        return None


def update_settings(path, changes: dict) -> None:
    """Set these keys of the settings file and keep every other key. Written whole or not at all (temporary file, then
    a rename). A file whose text cannot be used is kept beside it as .rulz_settings.unreadable-<time>.json. Raises
    OSError on failure, also when the file cannot be read now: writing then would lose the other keys."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with _settings_lock:
        payload = {**read_for_write(path)[0], **changes}
        try:
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            replace_file(tmp, path)
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()


def write_key(path, key: str, value) -> None:
    """Set one key of the settings file (update_settings)."""
    update_settings(path, {key: value})


def load(path) -> dict:
    """The saved notification settings; a missing or broken file reads as no channels."""
    return normalize(read_key(path, "notify"))


def save(path, data: dict) -> None:
    write_key(path, "notify", normalize(data))


# ---- the words

_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/)(?:[^\s\"'\\/]+[\\/])+([^\s\"'\\/]*)")


def _plain(text) -> str:
    """A line with every folder path cut down to its last name (no local paths leave this PC)."""
    return _PATH.sub(lambda m: m.group(1), str(text or "")).strip()


def _step(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return ""


def message(event: dict) -> tuple[str, str]:
    """(title, text) for an event: plain sentences with job names, steps and instance numbers, no paths."""
    kind = str(event.get("kind") or "")
    fleet = event.get("source") == "fleet"
    job = _plain(event.get("job")) or "(no job name)"
    step = _step(event.get("step"))
    at = f" at step {step}" if step else ""
    inst = event.get("instance")
    on = f" on instance {inst}" if inst not in (None, "") else ""
    if str(inst).startswith("salad:"):
        on = f" on {str(inst)[6:]} (SaladCloud)"
    extra = _plain(event.get("message"))
    untested = f". Not tested: {_plain(event.get('not_tested'))}" if event.get("not_tested") else ""
    if not fleet:
        if kind == "run_finished":
            return "Run finished", f"Run {job} finished{at}{untested}"
        if kind == "run_failed":
            return "Run failed", f"Run {job} failed{at}"
        if kind == "run_stopped":  # (untested: one that ended early by its own rule)
            return "Run stopped", f"Run {job} was stopped{at}{untested}"
        if kind == "test_finished":
            return "LoRA test finished", f"Run {job}: {extra}"
        if kind == "test_failed":
            return "LoRA test failed", f"Run {job}: {extra}"
        if kind == "run_slow":
            sec, ratio = event.get("seconds"), event.get("ratio")
            try:
                how = f": {float(sec):.1f} s a step now, about {float(ratio):.1f}x slower than at its fastest"
            except (TypeError, ValueError):
                how = ""
            return "Run getting slower", f"Run {job} is getting slower{at}{how}"
        if kind == "queue_empty":
            more = f". {_plain(event.get('countdown'))} (cancel it on the Monitor)" if event.get("countdown") else ""
            return "Queue empty", "The queue is empty: every run has ended and nothing is waiting" + more
        if kind == "queue_paused":
            n = event.get("waiting")
            runs = f" {n} runs wait." if isinstance(n, int) and n > 1 else ""
            return "Queue paused", (f"Run {job} could not start, so the queue is paused.{runs} Fix it, then resume the "
                                    f"queue. Why: {extra}")
        if kind == "autostop_failed":
            return "Instance still on", ("The runs are done, but the vast.ai instance could not stop itself, so it goes "
                                         f"on billing. It is tried again; or stop it on vast.ai. {extra}")
        if kind == "budget":
            return "Daily budget passed", (f"vast.ai spend today is about ${float(event.get('spent') or 0):.2f}, over "
                                           f"your daily budget of ${float(event.get('limit') or 0):.2f}")
        if kind == "credit_low":
            return "vast.ai credit low", (f"Your vast.ai credit lasts about {float(event.get('hours_left') or 0):.1f} "
                                          f"more hours, under the {float(event.get('limit') or 0):g} you set")
        if kind == "test":
            return "Test message", "This is a test message from RulZ AI Trainer"
        return "RulZ AI Trainer", extra or kind.replace("_", " ")
    if kind == "run_done":
        return "Run finished", f"Run {job}{on} finished{at}"
    if kind == "run_failed":
        return "Run failed", f"Run {job}{on} failed{at}"
    if kind == "run_lost":
        return "Run lost", f"Run {job}{on} was lost"
    if kind == "run_continued":
        return "Run continued", f"Run {job}{on} was continued after an interruption"
    if kind == "run_ended":
        return "Run ended early", f"Run {job}{on} ended early{at}"
    if kind == "dispatch_failed":
        return "Run not started", f"Run {job} could not be started{on}" + (f": {extra}" if extra else "")
    if kind == "instance_down":
        return "Instance down", f"Instance {inst} is down" if inst not in (None, "") else "An instance is down"
    if kind == "watch":
        return "Watch went off", extra or f"A watch went off{on}"
    if kind == "send_alert":
        return "Send needs you", extra or _plain(event.get("error")) or "A send to vast.ai needs your attention"
    return "RulZ AI Trainer", extra or kind.replace("_", " ")


def run_end_event(job: str, status: dict | None, killed: bool = False) -> dict:
    """The event for a run this WebUI watched end, from its status.json: an error is a failure; done without an
    error is finished when it reached its last step, else stopped; a run that never said it was done died
    (failed), unless you killed it (stopped)."""
    status = status if isinstance(status, dict) else {}
    try:
        step, total = int(status.get("step") or 0), int(status.get("total") or 0)
    except (TypeError, ValueError):
        step, total = 0, 0
    if status.get("error"):
        kind = "run_failed"
    elif status.get("done"):
        kind = "run_finished" if total and step >= total else "run_stopped"
    else:
        kind = "run_stopped" if killed else "run_failed"
    return {"kind": kind, "source": "local", "job": str(job), "step": step, "total": total}


def event_key(event: dict) -> str:
    """The key a channel's events list uses for this event."""
    kind = str(event.get("kind") or "")
    return f"fleet_{kind}" if event.get("source") == "fleet" else kind


# ---- sending

def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def _header(text: str) -> str:
    """A line for a request header: one line, and RFC 2047 (ntfy decodes it) when it is not plain ASCII."""
    line = " ".join(str(text).split())
    if line.isascii():
        return line
    return "=?UTF-8?B?" + base64.b64encode(line.encode("utf-8", "replace")).decode("ascii") + "?="


def _multipart(payload: dict, picture: tuple) -> tuple[bytes, str]:
    """Discord's upload: the message as payload_json and the file as files[0]. -> (body, content type)."""
    name, data, mime = picture
    mark = "rulz-" + uuid.uuid4().hex
    head = (f'--{mark}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
            "Content-Type: application/json\r\n\r\n"
            f'{json.dumps(payload)}\r\n--{mark}\r\nContent-Disposition: form-data; name="files[0]"; '
            f'filename="{name}"\r\nContent-Type: {mime}\r\n\r\n')
    return head.encode("utf-8") + data + f"\r\n--{mark}--\r\n".encode("ascii"), f"multipart/form-data; boundary={mark}"


def _request(channel: dict, title: str, text: str, event: dict | None, picture: tuple | None = None,
             link: str = "") -> urllib.request.Request:
    """The request for one message. picture: (file name, bytes, mime type); with neither it nor a link the request is
    the words alone."""
    url, kind = channel["url"], channel["kind"]
    if kind == "ntfy":
        click = {"Click": link} if link else {}
        if picture:  # the file is the body (PUT), so the words travel in headers
            name, data, mime = picture
            return urllib.request.Request(url, data=data, method="PUT",
                                          headers={"Filename": name, "Title": _header(title), "Message": _header(text),
                                                   "Content-Type": mime, **click})
        return urllib.request.Request(url, data=text.encode("utf-8"), method="POST",
                                      headers={"Title": _ascii(title), "Content-Type": "text/plain; charset=utf-8",
                                               **click})
    if kind == "discord":
        content = f"**{title}**\n{text}"
        more = f"\n<{link}>" if link else ""  # (<...>: no preview card for a page Discord cannot reach)
        body = {"content": content[:DISCORD_LIMIT - len(more)] + more}
        if picture:
            data, content_type = _multipart({**body, "attachments": [{"id": 0, "filename": picture[0]}]}, picture)
            return urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": content_type})
    else:
        body = {"title": title, "text": text, "event": event or {}}
        if picture:
            name, data, mime = picture
            body["picture"] = {"filename": name, "mime": mime, "base64": base64.b64encode(data).decode("ascii")}
        if link:
            body["link"] = link
    return urllib.request.Request(url, data=json.dumps(body, default=str).encode("utf-8"), method="POST",
                                  headers={"Content-Type": "application/json"})


def _retry_after(answer) -> float | None:
    """The seconds a service asked to be left alone (Retry-After), at most RETRY_AFTER_CAP; None when it did not say."""
    try:
        return min(max(float(answer.headers.get("Retry-After")), 0.0), RETRY_AFTER_CAP)
    except (AttributeError, TypeError, ValueError):
        return None


def _attempts(build: Callable, url: str, opener: Callable, timeout: float, sleep: Callable) -> tuple[bool, str]:
    """One request, tried again on a network error, a busy answer (429) or a server error."""
    last = ""
    for attempt in range(RETRIES + 1):
        wait = None
        try:
            req = build()
            resp = opener(req, timeout=timeout)
            try:
                status = int(getattr(resp, "status", None) or getattr(resp, "code", None) or 200)
                wait = _retry_after(resp) if status >= 400 else None
            finally:
                with contextlib.suppress(Exception):
                    resp.close()
            if status < 400:
                return True, ""
            last = f"The service answered HTTP {status}."
            if status < 500 and status != 429:
                return False, last  # a wrong URL or a refusal does not get better by asking again
        except urllib.error.HTTPError as e:
            last = f"The service answered HTTP {e.code}."
            if e.code < 500 and e.code != 429:
                return False, last
            wait = _retry_after(e)
        except Exception as e:  # noqa: BLE001  (never raises)
            reason = getattr(e, "reason", None) or str(e) or type(e).__name__
            last = _redact(f"{type(e).__name__}: {reason}", url)
        if attempt < RETRIES:
            with contextlib.suppress(Exception):
                sleep(0.5 * (attempt + 1) if wait is None else wait)
    return False, last


def send(channel: dict, title: str, text: str, picture=None, opener: Callable = urllib.request.urlopen,
         timeout: float = 10, event: dict | None = None, sleep: Callable = time.sleep,
         link: str = "") -> tuple[bool, str]:
    """Post one message to a channel. Retries twice on a network error, never raises, returns (ok, error text).
    The error text never holds the URL. picture: (file name, bytes, mime type) to send with it; when the service
    refuses it or it cannot be uploaded, the words go without it, and (True, why) says so."""
    url = str(channel.get("url") or "").strip()
    if not url:
        return False, "This channel has no URL."
    try:
        scheme = urlsplit(url).scheme
    except ValueError:  # (http://[half: no address)
        return False, "This is not a URL that can be read."
    if scheme not in ("http", "https"):
        return False, "The URL must start with http:// or https://."
    channel = {**channel, "url": url, "kind": channel.get("kind") if channel.get("kind") in CHANNEL_KINDS else "ntfy"}
    lost = ""
    if picture:
        ok, err = _attempts(lambda: _request(channel, title, text, event, picture, link), url, opener,
                            max(timeout, PICTURE_TIMEOUT), sleep)
        if ok:
            return True, ""
        lost = f"The message went without its picture. {err}"
    ok, err = _attempts(lambda: _request(channel, title, text, event, None, link), url, opener, timeout, sleep)
    return ok, lost if ok else err


def _once(load: Callable) -> Callable:
    """load() at most once, shared by the threads of one message; None when it fails."""
    lock, box = threading.Lock(), []

    def get():
        with lock:
            if not box:
                try:
                    box.append(load())
                except Exception:  # noqa: BLE001  (a picture that cannot be made: the words go alone)
                    box.append(None)
            return box[0]

    return get


class Notifier:
    """Sends events to the channels that asked for them, each send in its own daemon thread. get_settings() returns
    the normalized settings (the caller may cache); the last error per channel id is kept for the settings dialog."""

    def __init__(self, get_settings: Callable[[], dict], opener: Callable = urllib.request.urlopen,
                 threaded: bool = True, sleep: Callable = time.sleep):
        self.get_settings, self.opener, self.threaded, self.sleep = get_settings, opener, threaded, sleep
        self._lock = threading.Lock()
        self._errors: dict[str, str] = {}
        self._threads: list[threading.Thread] = []

    def channels_for(self, event: dict) -> list[dict]:
        key = event_key(event)
        return [c for c in self.get_settings().get("channels", []) if c.get("enabled") and key in c.get("events", [])]

    def wants(self, key: str) -> bool:
        return any(c.get("enabled") and key in c.get("events", []) for c in self.get_settings().get("channels", []))

    def _deliver(self, channel: dict, title: str, text: str, event: dict, picture: Callable | None = None,
                 link: str = "") -> tuple[bool, str]:
        ok, err = send(channel, title, text, picture() if picture else None, opener=self.opener, event=event,
                       sleep=self.sleep, link=link)
        with self._lock:
            if ok and not err:
                self._errors.pop(channel["id"], None)
            else:
                self._errors[channel["id"]] = err
        return ok, err

    def post(self, event: dict, picture: Callable | None = None, link: str = "") -> list[str]:
        """Send an event to every channel that wants it. Returns the ids it went to. Never raises. picture() makes the
        (file name, bytes, mime type) for the channels that send pictures: called in the send thread, and not at all
        when none does. link goes to the channels that ask for it. Neither is put into the event, which the generic
        webhook sends as it is."""
        try:
            targets = self.channels_for(event)
            if not targets:
                return []
            title, text = message(event)
        except Exception:  # noqa: BLE001
            return []
        shared = _once(picture) if picture else None
        for ch in targets:
            args = (ch, title, text, event, shared if ch.get("send_pictures") else None,
                    link if ch.get("link") else "")
            if self.threaded:
                t = threading.Thread(target=self._deliver, args=args, daemon=True, name="rulz-notify")
                with self._lock:
                    self._threads = [x for x in self._threads if x.is_alive()] + [t]
                t.start()
            else:
                self._deliver(*args)
        return [c["id"] for c in targets]

    def send_test(self, channel: dict) -> tuple[bool, str]:
        """A test message to one channel (the dialog's Send a test), whether or not it is enabled. Blocks."""
        event = {"kind": "test", "source": "local"}
        title, text = message(event)
        return self._deliver(_clean_channel(channel) or channel, title, text, event)

    def last_errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)

    def join(self, timeout: float = 5.0) -> None:
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout)


# ---- Fleet events

class FleetEventReader:
    """New lines of <fleet_home>/events.jsonl behind a cursor kept in <fleet_home>/notify_cursor.json, read and moved
    under notify.lock, so two processes (the WebUI and a daemon) never send the same event. With no cursor yet it
    starts at the last event: history is not replayed. A second reader with its own cursor_name and lock_name (the
    job notes' one, jobnotes.py) keeps its own place and never moves this one's."""

    def __init__(self, fleet_home, cursor_name: str = "notify_cursor.json", lock_name: str = "notify.lock"):
        self.home = Path(fleet_home)
        self.events_file = self.home / "events.jsonl"
        self.cursor_file = self.home / cursor_name
        self.lock = QueueLock(self.home / lock_name)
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
