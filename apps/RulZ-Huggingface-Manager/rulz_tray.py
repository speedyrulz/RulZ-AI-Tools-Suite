"""System tray supervisor for a browser-based RulZ app (Windows).

Run it with pythonw.exe (no console window) instead of running the server in a console window on the taskbar:

    pythonw rulz_tray.py --name "RulZ AI Trainer" --icon assets\\icon.ico --port 7870 --log logs\\webui.log
                         [--start-timeout 120] -- venv\\Scripts\\python.exe webui.py --port 7870 --open

It starts the program after "--" with no window (stdout and stderr go to the log), puts an icon in the notification
area (Open in browser, Open log, Quit), and ends the server when you choose Quit. The server has a console that is not
shown, so every console program it starts later (git, nvidia-smi, ffmpeg, training runs) inherits it and shows no
window either; that is why the server is started with python.exe and not pythonw.exe.

Every few seconds the tray asks the status route with the token (below). An app may answer "alerts", a list of
{"id", "kind": "ok", "error" or "warning", "title", "text"} with ids rising from 1; each new one is shown as a
notification (more than 3 at once: one summary, and each "warning" by itself). Nothing is shown under RULZ_BACKGROUND.

Quit asks http://127.0.0.1:<port>/_rulz/status first. Only an HTTP 200 answer with a JSON object whose "busy" is false
counts as idle and quits at once. {"busy": true, "what": "..."} gets a Yes/No question before its work is stopped, and
so does any other answer (an error, a timeout, a 404, no JSON, no true/false "busy"): the box then says the tray could
not tell whether a job is running. While a Quit is under way (its question open, or the server stopping) another Quit
is dropped, not queued. The status answer may also carry "urls": more addresses of the app (Tailscale), each of which
gets a menu item.

Then Quit stops the app gracefully: POST http://127.0.0.1:<port>/_rulz/quit with the header X-RulZ-Tray-Token, whose
value is a random token this program puts in the server's environment (RULZ_TRAY_TOKEN) when it starts it, so only the
tray that started a server can quit it. When the app accepts (2xx) and its server process ends within --quit-timeout
seconds (default 10), whatever the server had started that still runs is ended too (as taskkill /T would have). An app
without the route, a refusal, or a server that is still running then: the old way, taskkill /PID <pid> /T /F.

Another program (the RulZ launcher) can ask this tray to quit: right after it takes its mutex
(Local\\RulZTray-<name>-<port>) the tray creates one auto-reset named event, Local\\RulZTrayQuitAsk-<name>-<port>, and
keeps it for its whole life. <name> is --name with every run of other characters than letters, digits, "_", "." and "-"
turned into "_". Setting the event is the same as choosing Quit on the icon, busy question included (the tray always
decides about a running job); it is acted on once the icon is up, and a Set that comes earlier waits for that. A quit
that fails or is answered No keeps the icon (and the mutex), and setting the event again tries again. The other program
only opens the event, never creates it.

Generic and self-contained: standard library plus pystray and Pillow, no imports from the app. The same file is
copied into each RulZ browser app. Windows only at run time, but importable (and its pure parts testable) anywhere:
no Windows call happens at import time.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

LOG_LIMIT = 5 * 1024 * 1024  # a log over this is moved to <log>.1 (replacing the old one) before the server starts
STATUS_PATH = "/_rulz/status"
QUIT_PATH = "/_rulz/quit"
TOKEN_ENV = "RULZ_TRAY_TOKEN"  # the server's environment variable with the token its /_rulz/quit asks for
TOKEN_HEADER = "X-RulZ-Tray-Token"
ERROR_ALREADY_EXISTS = 183
CREATE_NO_WINDOW = 0x08000000
MB_YESNO, MB_ICONWARNING, MB_ICONERROR, MB_TOPMOST, MB_SETFOREGROUND = 0x4, 0x30, 0x10, 0x40000, 0x10000
IDYES = 6
TASKKILL_NOT_FOUND = 128  # taskkill's exit code for "no such process": the server is gone already
WM_CANCELMODE = 0x1F  # closes a menu its window has open
TAIL_LINES = 15
BACKGROUND_ENV = "RULZ_BACKGROUND"  # set by a coding agent that launches the app to test it
STATUS_EVERY = 5  # seconds between two status asks once the app is up
# what Windows takes for a notification, in UTF-16 units (its fields of 256 and 64 end in a zero)
NOTIFY_TEXT, NOTIFY_TITLE = 255, 63
NOTIFY_AT_ONCE = 3  # more new alerts than this become one summary


def background_mode(environ=None) -> bool:
    """RULZ_BACKGROUND is 1, true, yes or on (any case): nothing may open a browser or come to the front by itself."""
    env = os.environ if environ is None else environ
    return str(env.get(BACKGROUND_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


# ------------------------------------------------------------------ pure parts (tested without a display)


def parse_args(argv: list[str]) -> argparse.Namespace:
    """The supervisor's arguments, then "--", then the server command. Raises SystemExit (argparse's usage error) when
    "--" or the command is missing."""
    argv = list(argv)
    if "--" not in argv:
        raise SystemExit("usage: rulz_tray.py --name NAME --icon ICO --port PORT --log LOG [--start-timeout S] "
                         "[--quit-timeout S] -- <program> <args...>")
    i = argv.index("--")
    mine, command = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="rulz_tray.py", description="System tray supervisor for a RulZ browser app")
    ap.add_argument("--name", required=True)
    ap.add_argument("--icon", default="")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--start-timeout", type=float, default=120.0)
    ap.add_argument("--quit-timeout", type=float, default=10.0)  # how long a graceful quit may take; 0: never ask
    ap.add_argument("--selftest-quit-after", type=float, default=0.0, help=argparse.SUPPRESS)  # quit without asking
    ap.add_argument("--selftest-quit-ask", type=float, default=0.0, help=argparse.SUPPRESS)  # quit as the menu does, every N s
    a = ap.parse_args(mine)
    if not command:
        raise SystemExit("rulz_tray.py: no program after --")
    a.command = command
    return a


def rotate_log(path, limit: int = LOG_LIMIT) -> bool:
    """Move a log over `limit` bytes to <path>.1, replacing the old .1. True when it moved. Never raises."""
    try:
        p = Path(path)
        if p.is_file() and p.stat().st_size > limit:
            os.replace(p, p.with_name(p.name + ".1"))
            return True
    except OSError:
        pass
    return False


def tail_lines(path, n: int = TAIL_LINES, max_bytes: int = 64 * 1024) -> str:
    """The last `n` non-empty lines of a text file (read from its last `max_bytes`), "" when it cannot be read."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return ""
    lines = [ln for ln in data.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def parse_alerts(value) -> list[dict]:
    """The "alerts" of a status answer; an entry that is not exactly as described above is left out."""
    if not isinstance(value, list):
        return []
    return [{"id": a["id"], "kind": a["kind"] if a.get("kind") in ("error", "warning") else "ok",
             "title": a["title"], "text": a["text"]}
            for a in value
            if isinstance(a, dict) and type(a.get("id")) is int  # (not a bool)
            and isinstance(a.get("title"), str) and isinstance(a.get("text"), str)]


def new_alerts(alerts: list[dict], last_id: int) -> tuple[list[dict], int]:
    """(the alerts not shown yet, oldest first; the last id seen now). Ids that end below the last one seen mean the
    server restarted and counts from 1 again."""
    if not alerts:
        return [], last_id
    top = max(a["id"] for a in alerts)
    if top < last_id:
        last_id = 0
    return sorted((a for a in alerts if a["id"] > last_id), key=lambda a: a["id"]), top


def clip(text: str, limit: int) -> str:
    """`text` in at most `limit` UTF-16 units (an emoji takes two), never half a character."""
    text = text.replace("\0", " ")
    if len(text.encode("utf-16-le", "replace")) // 2 <= limit:
        return text
    out, used = [], 3  # for the "..."
    for ch in text:
        used += 2 if ord(ch) > 0xFFFF else 1
        if used > limit:
            break
        out.append(ch)
    return "".join(out) + "..."


def notifications(new: list[dict], name: str) -> list[tuple[str, str]]:
    """(text, title) of what to show for the new alerts. A warning says what is missing although the work finished: no
    count can say that, so it is never part of the summary."""
    def one(a: dict) -> tuple[str, str]:
        return clip(a["text"], NOTIFY_TEXT) or " ", clip(a["title"], NOTIFY_TITLE)
    rest = [a for a in new if a["kind"] != "warning"]
    if len(new) <= NOTIFY_AT_ONCE or len(rest) <= 1:
        return [one(a) for a in new]
    failed = sum(a["kind"] == "error" for a in rest)
    done = len(rest) - failed
    parts = []
    if done:
        parts.append(f"{done} transfer{'' if done == 1 else 's'} finished")
    if failed:
        parts.append(f"{failed} failed" if done else f"{failed} transfers failed")
    return [(", ".join(parts), clip(name, NOTIFY_TITLE)), *(one(a) for a in new if a["kind"] == "warning")]


def parse_status(text) -> dict:
    """The status endpoint's answer as {"busy": bool, "what": str, "urls": [str], "alerts": [dict]}. Anything
    unreadable, or not an object, is "not busy"."""
    empty = {"busy": False, "what": "", "urls": [], "alerts": []}
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return empty
    if not isinstance(data, dict):
        return empty
    urls = data.get("urls")
    urls = [u for u in urls if isinstance(u, str) and u.startswith(("http://", "https://"))] \
        if isinstance(urls, list) else []
    what = data.get("what")
    return {"busy": data.get("busy") is True, "what": what.strip() if isinstance(what, str) else "", "urls": urls,
            "alerts": parse_alerts(data.get("alerts"))}


def _sanitized(name: str) -> str:
    """The app name as it appears in the names of the tray's mutex and events."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def mutex_name(name: str, port: int) -> str:
    """The named mutex of one app on one port (one tray icon per app and port)."""
    return "Local\\RulZTray-" + _sanitized(name) + f"-{int(port)}"


def quit_event_name(name: str, port: int) -> str:
    """The tray's named event another program sets to quit it (as the menu's Quit does: ask first unless idle)."""
    return "Local\\RulZTrayQuitAsk-" + _sanitized(name) + f"-{int(port)}"


def busy_state(code, text) -> dict:
    """The status endpoint's answer (HTTP status `code`, body `text`) as {"state": "idle" | "busy" | "unknown",
    "what": str}. Idle ONLY for a 200 with a JSON object whose "busy" is false; busy for a 200 object with "busy" true;
    anything else (another status, no answer, not JSON, not an object, "busy" missing or not true/false) is unknown."""
    unknown = {"state": "unknown", "what": ""}
    if code != 200:
        return unknown
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return unknown
    if not isinstance(data, dict):
        return unknown
    if data.get("busy") is False:
        return {"state": "idle", "what": ""}
    if data.get("busy") is True:
        what = data.get("what")
        return {"state": "busy", "what": what.strip() if isinstance(what, str) else ""}
    return unknown


def tooltip(name: str, port: int, ready: bool, note: str = "") -> str:
    """The icon's tooltip (Windows cuts it at 127 characters)."""
    text = f"{name}: http://127.0.0.1:{port}" if ready else f"{name}: {note or 'starting…'}"
    return text[:127]


def quit_question(name: str, what: str) -> str:
    return f"{what} is still running. Quit {name} and stop it?"


def unknown_question(name: str) -> str:
    return (f"The tray couldn't tell whether {name} is running a job (it did not answer as expected). "
            f"Quit {name} anyway and stop anything it is doing?")


def local_url(port: int, path: str = "/") -> str:
    return f"http://127.0.0.1:{int(port)}{path}"


def _open_local(url: str, timeout: float):
    """urlopen for this computer's own addresses, never through a proxy: with HTTP_PROXY set the proxy's error page for
    a port nobody listens on read as "another program uses the port", and the app never started."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=timeout)


def http_answers(url: str, timeout: float = 2.0) -> bool:
    """True when something answers at `url`; any status counts (a 404 is an answer), and so does an answer that is not
    HTTP (another kind of server has the port). A refused or timed-out connection does not."""
    try:
        with _open_local(url, timeout):
            return True
    except (urllib.error.HTTPError, http.client.HTTPException):
        return True
    except (OSError, ValueError):  # URLError, refused, timeout, reset
        return False


def is_our_app(port: int, timeout: float = 1.5) -> bool:
    """True only when GET /_rulz/status answers 200 with a JSON object, as every RulZ app does. Another web server (a
    404, an HTML page) or an old version of the app without the route is not "our copy"."""
    try:
        with _open_local(local_url(port, STATUS_PATH), timeout) as r:
            if r.status != 200:
                return False
            return isinstance(json.loads(r.read(65536).decode("utf-8", errors="replace")), dict)
    except Exception:  # noqa: BLE001  (HTTP error, refused, timeout, not JSON)
        return False


def fetch_status(port: int, timeout: float = 2.0, token: str = "") -> dict:
    """GET /_rulz/status for its "urls" and, with the token, its "alerts" (any error or a 404 reads as "not busy",
    neither of them). Never used to decide that the app is idle: Quit asks check_busy. No proxy and no redirect: the
    token is for this computer only."""
    req = urllib.request.Request(local_url(port, STATUS_PATH), headers={TOKEN_HEADER: token} if token else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as r:
            return parse_status(r.read(262144).decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001  (HTTP error, refused, timeout: not busy)
        return parse_status(None)


def check_busy(port: int, timeout: float = 3.0) -> dict:
    """GET /_rulz/status for Quit: busy_state() of the answer. No proxy and no redirect (either is "unknown"); an
    error, a timeout or a non-200 status is "unknown", never "idle"."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(local_url(port, STATUS_PATH), timeout=timeout) as r:
            return busy_state(r.status, r.read(65536).decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001  (HTTP error, redirect, refused, timeout)
        return busy_state(None, None)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is not an answer to the quit request (and the token must not follow it anywhere): an HTTPError."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_quit(port: int, token: str, timeout: float = 3.0) -> bool:
    """POST /_rulz/quit with the token. True only when the app accepted (2xx); a 404/405 (an app without the route), a
    403, a refused or timed-out connection is False. Never through a proxy: the token is for this computer only."""
    if not token:
        return False
    req = urllib.request.Request(local_url(port, QUIT_PATH), data=b"", method="POST", headers={TOKEN_HEADER: token})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:  # noqa: BLE001  (HTTP error, refused, timeout)
        return False


def descendants(root: int, parents: dict[int, int]) -> list[int]:
    """The pids below `root` in a {pid: parent pid} map, parents before their children. A pid is listed once even if
    the map has a loop (pids are reused on Windows; open_tree also checks the start times)."""
    children: dict[int, list[int]] = {}
    for pid, ppid in parents.items():
        if pid != ppid:
            children.setdefault(ppid, []).append(pid)
    out: list[int] = []
    seen = {root}
    todo = [root]
    while todo:
        for pid in children.get(todo.pop(0), []):
            if pid not in seen:
                seen.add(pid)
                out.append(pid)
                todo.append(pid)
    return out


# ------------------------------------------------------------------ Windows helpers


TH32CS_SNAPPROCESS = 0x2
PROCESS_TERMINATE, SYNCHRONIZE, PROCESS_QUERY_LIMITED_INFORMATION = 0x1, 0x100000, 0x1000
WAIT_TIMEOUT = 0x102


def _kernel32():
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k.WaitForSingleObject.restype = wintypes.DWORD
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k.GetSystemTimeAsFileTime.argtypes = [ctypes.POINTER(wintypes.FILETIME)]
    return k


def process_parents() -> dict[int, int]:
    """{pid: parent pid} of every process now running (Windows); {} elsewhere or when it cannot be read."""
    if sys.platform != "win32":
        return {}
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    k = _kernel32()
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    snap = k.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == wintypes.HANDLE(-1).value:
        return {}
    out: dict[int, int] = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            out[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = k.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k.CloseHandle(snap)
    return out


def _start_time(k, handle) -> int:
    from ctypes import wintypes

    times = [wintypes.FILETIME() for _ in range(4)]
    if not k.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
        return -1
    return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime


def _now_filetime(k) -> int:
    from ctypes import wintypes

    t = wintypes.FILETIME()
    k.GetSystemTimeAsFileTime(ctypes.byref(t))
    return (t.dwHighDateTime << 32) | t.dwLowDateTime


class ProcessTree:
    """Open handles to the processes below the server (Windows; does nothing elsewhere, and never raises). An open
    handle keeps its pid from being reused, so end() ends only these very processes, and a process whose listed parent
    is one of them (or the server, whose handle is held too) really is its child, even after that parent has ended:
    taskkill /T cannot find such orphans. A process counts only when it started after its parent and before the
    process list was read (a pid that was freed and reused in between is not taken). close() when done."""

    def __init__(self, root: int):
        self.root = root
        self.handles: dict[int, int] = {}  # pid -> handle (the server's own is kept apart: it is never ended here)
        self.started: dict[int, int] = {}  # pid -> start time (FILETIME ticks)
        self.parents: dict[int, int] = {}  # held pid -> its parent's pid (an ended process is in no later list)
        self.root_handle = None
        if sys.platform == "win32":
            try:
                k = _kernel32()
                self.root_handle = k.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, root)
                if self.root_handle:
                    self.started[root] = _start_time(k, self.root_handle)
            except Exception:  # noqa: BLE001
                self.root_handle = None
        self.scan()

    def scan(self) -> None:
        """Take in the descendants that run now and are not held yet."""
        if not self.root_handle or self.started.get(self.root, -1) < 0:
            return
        try:
            k = _kernel32()
            listed_at = _now_filetime(k)  # read before the list: a process started later is not in it
            # with the held ones that have ended since: a venv's python.exe only starts the real server, and what that
            # one starts while it shuts down hangs below it (a held pid is not reused, so its parent stays right)
            parents = {**process_parents(), **self.parents}
            access = PROCESS_TERMINATE | SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
            for pid in descendants(self.root, parents):
                ppid = parents.get(pid)
                if pid in self.handles or ppid not in self.started:  # held already, or its parent was left out
                    continue
                h = k.OpenProcess(access, False, pid)
                if not h:
                    continue
                t = _start_time(k, h)
                if t < 0 or t < self.started[ppid] or t > listed_at:
                    k.CloseHandle(h)
                    continue
                self.started[pid] = t
                self.handles[pid] = h
                self.parents[pid] = ppid
        except Exception:  # noqa: BLE001
            pass

    def end(self) -> int:
        """Look again (children started meanwhile), then end each held process that still runs; the number ended."""
        if not self.root_handle:
            return 0
        self.scan()
        ended = 0
        try:
            k = _kernel32()
            for h in list(self.handles.values()):
                if k.WaitForSingleObject(h, 0) == WAIT_TIMEOUT and k.TerminateProcess(h, 1):
                    ended += 1
                    k.WaitForSingleObject(h, 5000)
        except Exception:  # noqa: BLE001
            pass
        return ended

    def close(self) -> None:
        if not self.root_handle:
            return
        try:
            k = _kernel32()
            for h in [*self.handles.values(), self.root_handle]:
                k.CloseHandle(h)
        except Exception:  # noqa: BLE001
            pass
        self.handles.clear()
        self.parents.clear()
        self.root_handle = None


def message_box(text: str, title: str, flags: int) -> int:
    """A Windows message box, always on top; returns the button id (IDYES = 6) or 0 where there is no Windows."""
    try:
        return int(ctypes.windll.user32.MessageBoxW(0, text, title, flags | MB_TOPMOST | MB_SETFOREGROUND))
    except Exception:  # noqa: BLE001  (not Windows)
        return 0


def close_icon_menu(icon) -> None:
    """Close the icon's right-click menu if it is open. Never raises."""
    hwnd = getattr(icon, "_menu_hwnd", None)
    if hwnd:
        try:
            ctypes.windll.user32.PostMessageW(ctypes.c_void_p(hwnd), WM_CANCELMODE, 0, 0)
        except Exception:  # noqa: BLE001  (not Windows)
            pass


def take_mutex(name: str):
    """Create the named mutex. Returns (handle, already_there); the handle must stay referenced while we run."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    handle = kernel32.CreateMutexW(None, False, name)
    return handle, ctypes.get_last_error() == ERROR_ALREADY_EXISTS


def create_quit_event(name: str):
    """Create the named event (auto-reset, not signalled) another program sets to make this tray quit. The handle, or
    None when it could not be created or there is no Windows. Never raises. The handle must stay open while we run."""
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateEventW.restype = ctypes.c_void_p
        kernel32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        return kernel32.CreateEventW(None, False, False, name) or None
    except Exception:  # noqa: BLE001  (not Windows)
        return None


_wait_single = None  # WaitForSingleObject with its prototype, made once (the watcher calls it every 500 ms)


def wait_for_quit_event(handle, timeout_ms: int) -> bool:
    """Wait up to `timeout_ms` for the event: True when it was set (an auto-reset event is cleared by this wait), False
    on a timeout. Raises OSError when the wait itself fails."""
    global _wait_single
    if _wait_single is None:
        fn = ctypes.WinDLL("kernel32", use_last_error=True).WaitForSingleObject
        fn.restype = ctypes.c_ulong
        fn.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        _wait_single = fn
    r = _wait_single(handle, int(timeout_ms))
    if r == WAIT_TIMEOUT:
        return False
    if r == 0:  # WAIT_OBJECT_0
        return True
    raise OSError(f"WaitForSingleObject returned {r:#x} (error {ctypes.get_last_error()})")


def load_icon_image(icon_path: str):
    """The tray image from an .ico (its 32 px frame, else the largest up to 64 px, else the first); a plain square when
    the file cannot be read."""
    from PIL import Image

    try:
        im = Image.open(icon_path)
        sizes = sorted(getattr(getattr(im, "ico", None), "sizes", lambda: set())(), key=lambda s: s[0])
        if sizes:
            pick = (32, 32) if (32, 32) in sizes else max((s for s in sizes if s[0] <= 64), default=sizes[0])
            im.size = pick
        im.load()
        return im.convert("RGBA")
    except Exception:  # noqa: BLE001
        return Image.new("RGBA", (32, 32), (60, 100, 200, 255))


# ------------------------------------------------------------------ the supervisor


class Tray:
    def __init__(self, args: argparse.Namespace):
        self.a = args
        self.name = args.name
        self.port = args.port
        self.log_path = Path(args.log)
        self.proc: subprocess.Popen | None = None
        self.icon = None
        self.quitting = threading.Event()
        self.ready = False
        self.urls: list[str] = []
        self.last_alert = 0  # the id of the newest alert shown
        self.warned = False
        self.stop_failed = False  # stop_server already told the user the server may still run
        self.stop_requested = False  # a Quit began: a server that ends now ended because of it, not by itself
        self.monitor_thread: threading.Thread | None = None
        self.lock = threading.Lock()  # one Quit at a time: held across the Status check and the Yes/No box
        self.decide = threading.Lock()  # held only to test-and-set `quitting`, never across a message box
        self.logf = None  # the log, open for the server's stdout and stderr and for our own lines
        self.token = ""  # the server's RULZ_TRAY_TOKEN, set by start_server: what its /_rulz/quit asks for
        self.quit_event = None  # the handle of the QuitAsk event (main() creates it); None: missing
        self.ended = threading.Event()  # set when the icon is gone for good: the event watcher ends then
        # Taken (without waiting) when a Quit request is accepted, released when that Quit is over (a No, a failed stop,
        # an error): a request that comes while one is under way is dropped, never queued behind it.
        self.quit_guard = threading.Lock()
        self.icon_stop_wanted = False  # stop_icon() was called: an icon not running yet stops as soon as it is up
        self.icon_stop = threading.Event()  # set with it: make_icon_stop (started by run) starts its work then

    # -- logging (pythonw has no stdout/stderr: everything goes to the log file)
    def log(self, text: str) -> None:
        """Append a line. While the server runs this uses the very handle the server writes through: two handles on one
        file have separate write positions on Windows, and the later writer would overwrite the earlier one's text."""
        line = f"[rulz_tray {datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n".encode("utf-8", errors="replace")
        try:
            if self.logf is not None:
                self.logf.write(line)
                self.logf.flush()
                return
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "ab") as f:
                f.write(line)
        except (OSError, ValueError):
            pass

    def fail(self, text: str) -> None:
        self.log(text)
        message_box(text, self.name, MB_ICONERROR)

    # -- the server
    def start_server(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rotate_log(self.log_path)
        self.token = secrets.token_urlsafe(32)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", TOKEN_ENV: self.token}
        logf = self.logf = open(self.log_path, "ab")  # stays open: see log()
        banner = f"\n===== {self.name} started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}: {self.a.command!r} =====\n"
        logf.write(banner.encode("utf-8", errors="replace"))
        logf.flush()
        flags = CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(self.a.command, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                     env=env, creationflags=flags)
        self.log(f"server pid {self.proc.pid}")

    def stop_gracefully(self, proc, tree) -> bool:
        """Ask the app to quit (POST /_rulz/quit) and wait up to --quit-timeout seconds for its server to end, then end
        whatever the server had started that still runs (`tree`: taskkill /T cannot find those once the server is gone).
        True when the server ended this way; False, having ended nothing, when the app refused or did not end in time."""
        if not request_quit(self.port, self.token):
            self.log("the app did not take the quit request: ending its server")
            return False
        self.set_tip(False, "stopping…")
        try:
            proc.wait(timeout=self.a.quit_timeout)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                self.log(f"the server still ran {self.a.quit_timeout:g} s after the quit request: ending it")
                return False
        ended = tree.end()
        self.log(f"the server ended after the quit request (exit {proc.poll()})"
                 + (f"; ended {ended} process(es) it had started" if ended else ""))
        return True

    def stop_server(self) -> bool:
        """Stop gracefully first (stop_gracefully); failing that, kill_server (taskkill /T /F). The handles to the
        server's processes (ProcessTree) are taken before the quit request and kept until both are done, so whatever the
        server left running is ended either way. True when the server is gone; False after an error box says it may
        still be running (the icon must not just vanish then)."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return True
        tree = ProcessTree(proc.pid) if self.token and self.a.quit_timeout > 0 else None
        try:
            if tree is not None and self.stop_gracefully(proc, tree):
                return True
            gone = self.kill_server(proc)
            if gone and tree is not None:
                ended = tree.end()  # (the server ended on its own just before taskkill: /T no longer finds its children)
                if ended:
                    self.log(f"ended {ended} more process(es) the server had started")
            return gone
        finally:
            if tree is not None:
                tree.close()

    def kill_server(self, proc) -> bool:
        """taskkill /PID <pid> /T /F (the server and everything it started), then wait for it. A taskkill that fails (it
        raises, or exits non-zero while the server still runs) falls back to proc.kill(). True when the server is gone;
        False after an error box says it may still be running."""
        pid = proc.pid
        code = None
        try:
            r = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW,
                               timeout=30)
            code = r.returncode
        except Exception as e:  # noqa: BLE001
            self.log(f"taskkill failed: {e!r}")
        if code != 0 and proc.poll() is None:  # (128 = no such process: not an error, and nothing to kill then)
            if code not in (None, TASKKILL_NOT_FOUND):
                self.log(f"taskkill exited with code {code}")
            try:
                proc.kill()
            except OSError as e:
                self.log(f"kill failed: {e!r}")
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        if proc.poll() is None:
            self.stop_failed = True
            self.fail(f"{self.name} could not be stopped: its server (process {pid}) may still be running. "
                      f"End it in the Task Manager if needed. The log is at {self.log_path.resolve()}.")
            return False
        return True

    # -- the icon
    def set_tip(self, ready: bool, note: str = "") -> None:
        if self.icon is not None:
            try:
                self.icon.title = tooltip(self.name, self.port, ready, note)
            except Exception:  # noqa: BLE001
                pass

    def open_browser(self, *_):
        webbrowser.open(local_url(self.port))

    def open_log(self, *_):
        try:
            os.startfile(str(self.log_path))  # type: ignore[attr-defined]  (Windows)
        except Exception as e:  # noqa: BLE001
            self.log(f"open log failed: {e!r}")

    def menu_items(self):
        import pystray

        items = [pystray.MenuItem("Open in browser", self.open_browser, default=True),
                 pystray.MenuItem("Open log", self.open_log)]
        for i, url in enumerate(list(self.urls)):
            label = "Open Tailscale address" if len(self.urls) == 1 else f"Open Tailscale address {i + 1}"
            items.append(pystray.MenuItem(label, lambda *_a, u=url: webbrowser.open(u)))
        items += [pystray.Menu.SEPARATOR, pystray.MenuItem("Quit", self.on_quit)]
        return items

    def on_quit(self, *_):
        self.start_quit("Quit on the icon")

    def start_quit(self, source: str) -> bool:
        """Start a Quit (ask unless idle) on a thread of its own. While another is under way (its question open, or the
        server stopping) this request is dropped and logged, not queued: a queued one could stop a job after the user
        had answered No. True when it started."""
        if not self.quit_guard.acquire(blocking=False):
            self.log(f"{source}: a quit is under way already, this request is dropped")
            return False

        def run():
            try:
                self.quit(ask=True)
            except Exception:  # noqa: BLE001  (logged; the guard is released so a later request can retry)
                self.log("quit failed:\n" + traceback.format_exc())
            finally:
                self.quit_guard.release()

        try:
            threading.Thread(target=run, name="rulz-tray-quit", daemon=True).start()
        except Exception:
            self.quit_guard.release()
            raise
        return True

    def stop_icon(self) -> None:
        """End the icon's loop. pystray ignores stop() on an icon that is not running yet, so on_icon_ready stops it
        then."""
        self.icon_stop_wanted = True
        self.icon_stop.set()
        if self.icon is not None:
            self.icon.stop()

    def make_icon_stop(self, every: float = 0.5, give_up: float = 10.0, leave=os._exit) -> None:
        """A thread of its own, from run(): after stop_icon(), see to it that the icon's loop really ends. Windows drops
        pystray's one stop message when the icon's right-click menu is open at that moment, and the tray then stayed for
        good with its server gone (the launcher said "still running", and every Quit was ignored). So the menu
        is closed and the message sent again every `every` seconds, and after `give_up` seconds the icon is taken away and the process ends. The
        server has ended already whenever stop_icon() is called."""
        self.icon_stop.wait()
        deadline = time.monotonic() + give_up
        while not self.ended.wait(every):
            if time.monotonic() >= deadline:
                self.log(f"the icon did not close within {give_up:g} s: ending the tray")
                try:
                    self.icon.visible = False
                except Exception:  # noqa: BLE001
                    pass
                leave(0)
                return
            close_icon_menu(self.icon)  # (while it is open it takes every stop message)
            try:
                self.icon._stop()  # (pystray's stop() sends the message only the first time)
            except Exception:  # noqa: BLE001  (its window is gone: the loop is ending)
                pass

    def on_icon_ready(self, icon) -> None:
        """pystray's setup callback (its own thread, once the icon's loop runs): show the icon, then start watching the
        quit event. Only now: a request acted on earlier could not stop an icon that is not running yet. A Set that
        came before waits in the event (auto-reset events stay set until a wait takes them)."""
        icon.visible = True
        if self.icon_stop_wanted:  # stopped before the loop ran (the server ended at once)
            icon.stop()
            return
        if self.quit_event:
            threading.Thread(target=self.watch_quit_event, name="rulz-tray-events", daemon=True).start()

    # -- quit requests from another program (the launcher): the named event
    def watch_quit_event(self, wait=None, timeout_ms: int = 500) -> None:
        """Wait on the QuitAsk event until the tray ends (`ended`, looked at between waits of `timeout_ms`), and on
        each Set start a Quit as the menu's does. It keeps watching after a Quit that failed or that the user answered
        No: setting the event again retries. `wait(handle, timeout_ms)` is True when the event was set."""
        wait = wait or wait_for_quit_event
        handle = self.quit_event
        if not handle:
            return
        while not self.ended.is_set():
            try:
                fired = wait(handle, timeout_ms)
            except Exception as e:  # noqa: BLE001  (WAIT_FAILED: never spin on it)
                self.log(f"waiting for the quit event failed: {e!r}; Quit from another program no longer works")
                return
            if fired and not self.ended.is_set():
                self.log("quit requested by another program")
                self.start_quit("quit requested by another program")

    def quit(self, ask: bool = True) -> None:
        """Quit: ask first unless the app says it is idle (busy, or it could not tell), then end the server and the
        icon."""
        with self.lock:
            if self.quitting.is_set():
                return
            if ask:
                st = check_busy(self.port)
                if st["state"] != "idle":
                    text = (quit_question(self.name, st["what"] or "Work") if st["state"] == "busy"
                            else unknown_question(self.name))
                    if message_box(text, self.name, MB_YESNO | MB_ICONWARNING) != IDYES:
                        self.log("quit answered No")
                        return
            with self.decide:
                if self.quitting.is_set():  # the server ended while the box was up: the monitor owns the shutdown
                    return
                self.quitting.set()
        self.log("quit")
        self.stop_requested = True
        if not self.stop_server():
            # The server may still run (the error box said so): keep the icon so that Quit can be tried again, and watch
            # the server again (the monitor ended when `quitting` was set).
            self.log("the server could not be stopped: the icon stays")
            self.set_tip(self.ready, "" if self.ready else "starting…")  # (not "stopping…" any more)
            with self.decide:
                self.quitting.clear()
            self.stop_failed = False
            self.restart_monitor()
            return
        self.stop_icon()

    def restart_monitor(self) -> None:
        t = self.monitor_thread
        if t is not None and t is not threading.current_thread():
            t.join(3)  # it ends within a second of `quitting` having been set
        if t is None or not t.is_alive():
            self.monitor_thread = threading.Thread(target=self.monitor, name="rulz-tray-monitor", daemon=True)
            self.monitor_thread.start()

    # -- watching the server
    def monitor(self) -> None:
        started = time.time()
        last_status = 0.0
        while not self.quitting.is_set():
            code = self.proc.poll() if self.proc is not None else 0
            if code is not None:
                with self.decide:  # never held across a box: a Quit box open in another thread does not block this
                    if self.quitting.is_set():
                        return
                    self.quitting.set()
                if code == 0 or self.stop_requested:  # (killed by our own Quit that had not worked in time: no error)
                    self.log(f"server ended (exit {code})")
                else:
                    tail = tail_lines(self.log_path)
                    self.log(f"server ended with exit code {code}")
                    message_box(f"{self.name} stopped with an error. The log is at {self.log_path.resolve()}.\n\n{tail}",
                                self.name, MB_ICONERROR)
                self.stop_icon()
                return
            if not self.ready:
                if http_answers(local_url(self.port, STATUS_PATH), 1.0):
                    self.ready = True
                    self.set_tip(True)
                    self.refresh_urls()
                    last_status = time.time()
                elif not self.warned and time.time() - started > self.a.start_timeout:
                    self.warned = True
                    self.log(f"port {self.port} did not answer within {self.a.start_timeout:g} s")
                    self.set_tip(False, "not answering (see the log)")
                    threading.Thread(
                        target=message_box, daemon=True,
                        args=(f"{self.name} has not answered on port {self.port} after {self.a.start_timeout:g} "
                              f"seconds. It is still running; the log is at {self.log_path.resolve()}.\n\n"
                              f"{tail_lines(self.log_path)}", self.name, MB_ICONWARNING)).start()
            elif time.time() - last_status > STATUS_EVERY:
                self.refresh_urls()
                last_status = time.time()
            self.quitting.wait(0.5)

    def show_alerts(self, alerts: list[dict]) -> None:
        """Show the alerts that are new. Until the icon is up they are left for the next ask."""
        quiet = background_mode()
        if not quiet and not getattr(self.icon, "visible", False):
            return
        new, self.last_alert = new_alerts(alerts, self.last_alert)
        if quiet:
            return
        for text, title in notifications(new, self.name):
            try:
                self.icon.notify(text, title)
            except Exception as e:  # noqa: BLE001  (notifications off, or no support for them)
                self.log(f"notification failed: {e!r}")

    def refresh_urls(self) -> None:
        """Ask the status route: new alerts are shown, and the menu follows the "urls"."""
        status = fetch_status(self.port, token=self.token)
        self.show_alerts(status["alerts"])
        urls = status["urls"]
        if urls != self.urls:
            self.urls = urls
            if self.icon is not None:
                try:
                    self.icon.update_menu()
                except Exception:  # noqa: BLE001
                    pass

    def run(self) -> int:
        import pystray

        self.start_server()
        image = load_icon_image(self.a.icon) if self.a.icon else load_icon_image("")
        self.icon = pystray.Icon("rulz_tray_" + str(self.port), image, tooltip(self.name, self.port, False), pystray.Menu(self.menu_items))
        self.monitor_thread = threading.Thread(target=self.monitor, name="rulz-tray-monitor", daemon=True)
        self.monitor_thread.start()
        if self.a.selftest_quit_after > 0:
            threading.Timer(self.a.selftest_quit_after, lambda: self.quit(ask=False)).start()
        if self.a.selftest_quit_ask > 0:
            def again():
                while not self.quitting.wait(self.a.selftest_quit_ask):
                    self.quit(ask=True)
            threading.Thread(target=again, name="rulz-tray-selftest", daemon=True).start()
        threading.Thread(target=self.make_icon_stop, name="rulz-tray-stop", daemon=True).start()
        try:
            self.icon.run(setup=self.on_icon_ready)  # (the quit event is watched from on_icon_ready on)
        finally:
            self.ended.set()  # (also when it raised: make_icon_stop must not end the process under main()'s error box)
        if not self.stop_failed:
            self.stop_server()  # (a no-op unless the icon ended some other way)
        return 0


def port_listens(port: int, timeout: float = 0.5) -> bool:
    """Whether any program listens on this PC's ``port``. A listening one takes the connection at once, but Windows needs
    2 seconds to report that nobody does, so the HTTP questions below waited out their full time at every start."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout).close()
        return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    os.chdir(Path(__file__).resolve().parent)  # the app's folder: relative --icon / --log / program paths read from it
    tray = Tray(args)
    try:
        handle, already = take_mutex(mutex_name(args.name, args.port))
        if already:
            if not background_mode():  # RULZ_BACKGROUND: a second launch must not pop a browser tab up
                webbrowser.open(local_url(args.port))
            return 0
        # Right after the mutex (never in a second copy: the event belongs to the tray that runs), so another program
        # that sees the mutex finds the event too.
        tray.quit_event = create_quit_event(quit_event_name(args.name, args.port))
        if not tray.quit_event:
            tray.log("the quit event could not be created: only the icon's Quit can end this tray")
        taken = port_listens(args.port)
        if taken and is_our_app(args.port):  # a copy runs already (console mode, an old tray)
            if not background_mode():
                webbrowser.open(local_url(args.port))
            return 0
        if taken and http_answers(local_url(args.port, STATUS_PATH), 1.5):  # something else answers on our port
            tray.fail(f"{args.name} can't start: port {args.port} is already in use by another program. Close it, "
                      f"or start {args.name} on another port.")
            return 1
        tray._mutex = handle  # kept for the life of the process
        return tray.run()
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001  (never fail silently: pythonw shows nothing)
        text = traceback.format_exc()
        tray.log("rulz_tray.py failed:\n" + text)
        message_box(f"{args.name}: the tray program failed.\n\nThe log is at {tray.log_path.resolve()}.\n\n"
                    f"{text.strip().splitlines()[-1]}", args.name, MB_ICONERROR)
        try:
            tray.stop_server()
        except Exception:  # noqa: BLE001
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
