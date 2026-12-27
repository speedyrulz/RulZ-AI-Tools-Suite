"""Phone alerts: tell you about a crash, a stuck server, a failed job or an empty queue through ntfy, a Discord
webhook, a JSON webhook or a command of your own. The sending side only: no window code, standard library only.

The window owns one ``Alerts``::

    alerts = Alerts(secrets_path(store.path), on_problem=some_signal.emit)   # Signal(str, str)
    alerts.configure([Channel("ntfy", url="https://ntfy.sh/my-topic")])     # validates and saves
    alerts.send(Event(CRASHED, server="Flux", server_id=pid, exit_code=1))  # never blocks, never raises
    alerts.test(channel, test_signal.emit)                                  # test_signal = Signal(bool, str)
    alerts.close()                                                          # at exit: at most about 2 seconds

``on_problem(server_id, text)`` and the test's callback are called from a background thread: hand them a
Qt signal's ``emit``, never a widget method.

**Secrets.** An address, access token or command is a secret. The settings live only in their own private file
next to the config (privatefile.py, the way the control token is stored), never in config.json. No error text,
exception, repr or callback of this module holds any of them: every reason is a fixed sentence.

**What is in a message.** It is built from the typed fields of ``Event`` only: the server's name, counts, a
duration, a node type, an error type and an exit code. There is no free text field, so no prompt, path,
address or error text can get in (a node or error type that does not look like one is left out).

**Proxy.** An https address on the internet goes through the system's proxy settings (environment variables
or the Windows proxy settings), where it stays encrypted end to end. A loopback or private address, and so
every plain http address, is reached directly: an unencrypted token must not pass through a proxy.

**Flood limits.** "Not responding" once in 15 minutes for each server (the window keeps "job failed" to once
a minute, with jobs.FailureLimiter), and at
most 10 messages in 10 minutes altogether ("gave up restarting" may use 3 more, being the last word of a
crash loop). The next message that goes out says how many were held back. A channel that fails is reported once in 10
minutes for each server and reason.

**Your own command** is an argument list, never a shell string. It gets the message in the environment
variables RULZ_ALERT_EVENT, _SERVER, _TITLE, _MESSAGE, _JOBS, _FAILED, _SECONDS, _NODE_TYPE, _ERROR_TYPE,
_EXIT_CODE and _TRIES, and {event}, {server}, {title} and {message} in its arguments are replaced (one value
stays inside one argument; a server name starting with "-" may look like an option to your program). A
program that reads its arguments as code again (cmd, .bat and .cmd files, PowerShell, sh, bash, wsl) cannot
take placeholders: use the variables. For .bat, .cmd and cmd the variables' values also lose the characters
cmd.exe would act on, so that %RULZ_ALERT_MESSAGE% is harmless there. The command has no window, its output
is thrown away. What it started may finish too; after 30 seconds, or when the launcher closes, whatever is
left is ended.

**Channels** are sent to side by side, each in its own order, so a slow or dead one holds no other up.
**Retries** happen only for what certainly did not arrive (no connection, 429, 503): never twice.
"""
from __future__ import annotations

import collections
import email.utils
import http.client
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlsplit, urlunsplit

from . import APP_NAME, __version__
from .model import try_again
from .privatefile import restrict_to_user, write_private_file
from .winjob import ServerJob, bundle_dlls_cleared, resume_process
from .winlaunch import scrubbed_environment

NTFY, DISCORD, WEBHOOK, COMMAND = "ntfy", "discord", "webhook", "command"
KINDS = {NTFY: "ntfy", DISCORD: "Discord webhook", WEBHOOK: "JSON webhook", COMMAND: "Your own command"}

CRASHED, GAVE_UP, NOT_RESPONDING = "crashed", "gave_up", "not_responding"
JOB_FAILED, QUEUE_FINISHED = "job_failed", "queue_finished"
EVENTS = {CRASHED: "A server crashed", GAVE_UP: "A server was not restarted again",
          NOT_RESPONDING: "A server is not answering", JOB_FAILED: "A job failed",
          QUEUE_FINISHED: "A queue finished"}
_TITLES = {CRASHED: "Server crashed", GAVE_UP: "Not restarted", NOT_RESPONDING: "Server not answering",
           JOB_FAILED: "Job failed", QUEUE_FINISHED: "Queue finished", "test": "Test message"}

FILE_SUFFIX = ".alerts.json"
MAX_CHANNELS = 8
NOT_RESPONDING_GAP = 15 * 60.0
PROBLEM_GAP = 10 * 60.0
WINDOW, WINDOW_LIMIT, GAVE_UP_EXTRA = 10 * 60.0, 10, 3
QUEUE_SIZE = 50
CLOSE_WAIT = 2.0
_POLL = 0.05                              # between two looks at what a command started
DISCORD_LIMIT = 1900                      # Discord refuses a message over 2000 characters
_NAME_LIMIT = 60
_FILE_LIMIT = 256 * 1024
_CREATE_NO_WINDOW, _CREATE_SUSPENDED = 0x08000000, 0x00000004
_SHELLS = {"cmd", "powershell", "pwsh", "sh", "bash", "wsl"}
_PLACEHOLDER = re.compile(r"\{(event|server|title|message)\}")
_CMD_SAFE = str.maketrans({'"': "'", "&": "+", "|": "/", "<": "[", ">": "]", "(": "[", ")": "]",
                           "^": " ", "%": " ", "!": "."})
_ENV_NAMES = ("EVENT", "SERVER", "TITLE", "MESSAGE", "JOBS", "FAILED", "SECONDS", "NODE_TYPE", "ERROR_TYPE",
              "EXIT_CODE", "TRIES")
_LOCAL_NETS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
    "::1/128", "fc00::/7", "fe80::/10"))


class AlertError(ValueError):
    """Something about a channel is not usable. The text is plain and never holds the value."""


@dataclass(frozen=True)
class Channel:
    """One place to send to. ``url`` for ntfy, Discord and the webhook, ``token`` (optional) for ntfy,
    ``command`` for your own command. The three are secrets and are left out of the repr."""
    kind: str
    url: str = field(default="", repr=False)
    token: str = field(default="", repr=False)
    command: str = field(default="", repr=False)
    events: frozenset = frozenset(EVENTS)
    enabled: bool = True


@dataclass(frozen=True)
class Event:
    kind: str
    server: str = ""
    server_id: str = ""           # for the limits only, never sent; the name is used without it
    jobs: int = 0
    failed: int = 0
    seconds: float = 0.0
    node_type: str = ""
    error_type: str = ""
    exit_code: int | None = None
    tries: int = 0


@dataclass(frozen=True)
class Message:
    kind: str
    title: str
    text: str
    discord_text: str
    data: dict
    server_id: str = ""


def secrets_path(config_path: Path) -> Path:
    """The private settings file of a config file: next to it, named after it."""
    config_path = Path(config_path)
    return config_path.with_name(config_path.stem + FILE_SUFFIX)


def mask_url(url: str) -> str:
    """An address for the screen: scheme and host only (the rest is the secret)."""
    try:
        parts = urlsplit(url.strip())
        host, port = parts.hostname, parts.port
    except ValueError:
        return "..." if url else ""
    if not parts.scheme or not host:
        return "..." if url else ""
    host = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}" + ("/..." if parts.path.strip("/") else "")


# ---------------------------------------------------------------------- validation
def _is_local(host: str) -> bool:
    """True for this PC and private network addresses (written as an address, or "localhost")."""
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    address = getattr(address, "ipv4_mapped", None) or address
    return any(address in net for net in _LOCAL_NETS)


def _check_url(kind: str, url: str) -> None:
    if not url:
        raise AlertError("Enter the address.")
    if len(url) > 2000 or any(not 33 <= ord(c) <= 126 or c == "\\" for c in url):
        raise AlertError("The address holds a space or another character an address cannot have.")
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        parts, host, port = None, None, None
    if parts is None or parts.scheme not in ("http", "https") or not host or port == 0:
        raise AlertError("This is not a full address. It starts with https://.")
    if "@" in parts.netloc:
        raise AlertError("Do not put a user name or password in the address.")
    if parts.fragment:
        raise AlertError("The address cannot hold a # part.")
    if parts.scheme == "http" and not _is_local(host):
        raise AlertError("Use https. Plain http is only accepted for this PC (localhost) and private network "
                         "addresses such as 192.168.1.5.")
    if kind == NTFY:
        topic = parts.path.rstrip("/").rsplit("/", 1)[-1]
        if parts.query or not re.fullmatch(r"[-_A-Za-z0-9]{1,64}", topic):
            raise AlertError("The ntfy address ends with your topic, as in https://ntfy.sh/my-topic (letters, "
                             "digits, - and _, at most 64).")
    if kind == DISCORD and not re.search(r"/api(/v\d+)?/webhooks/\d+/[\w-]+/?$", parts.path):
        raise AlertError("This is not a Discord webhook address. Copy it from the channel's settings, under "
                         "Integrations, Webhooks.")


def split_command(line: str) -> list[str]:
    """A command line as Windows programs read it: spaces separate, double quotes group, a backslash is an
    ordinary character except right before a quote (\\" is a quote). Single quotes are ordinary."""
    args: list[str] = []
    current: list[str] = []
    quoted = started = False
    slashes = 0
    for char in line:
        if char == "\\":
            slashes += 1
            started = True
            continue
        if char == '"':
            current.append("\\" * (slashes // 2))
            if slashes % 2:
                current.append('"')
            else:
                quoted = not quoted
            started, slashes = True, 0
            continue
        current.append("\\" * slashes)
        slashes = 0
        if char in " \t\r\n" and not quoted:
            if started:
                args.append("".join(current))
            current, started = [], False
        else:
            current.append(char)
            started = True
    current.append("\\" * slashes)
    if quoted:
        raise AlertError("A quote in the command is not closed.")
    if started:
        args.append("".join(current))
    return args


def _program_kind(program: str) -> str:
    """"cmd" for what cmd.exe reads, "shell" for other programs that read arguments as code, else ""."""
    name = program.replace("\\", "/").rsplit("/", 1)[-1].rstrip(". ").lower()
    stem, ext = os.path.splitext(name)
    if ext in (".bat", ".cmd") or (stem == "cmd" and ext in ("", ".exe")):
        return "cmd"
    return "shell" if stem in _SHELLS and ext in ("", ".exe") else ""


def _refuses_placeholders(program: str, args: list[str]) -> bool:
    return bool(_program_kind(program)) and any(_PLACEHOLDER.search(a) for a in args)


_POWERSHELL_HINT = (" PowerShell also ends like this when it may not run the script: put -ExecutionPolicy "
                    "RemoteSigned before -File.")


def _is_powershell(command: str) -> bool:
    name = split_command(command)[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
    return os.path.splitext(name)[0] in ("powershell", "pwsh")


_PLACEHOLDER_REASON = ("This program would read {server} or {message} as part of a command. Use the "
                       "RULZ_ALERT_... environment variables instead.")


def validate(channel: Channel) -> Channel:
    """The channel with its values trimmed, or AlertError. A channel that is switched off may be empty."""
    if channel.kind not in KINDS:
        raise AlertError("Unknown kind of channel.")
    url = channel.url.strip() if channel.kind != COMMAND else ""
    token = channel.token.strip() if channel.kind == NTFY else ""
    command = channel.command.strip() if channel.kind == COMMAND else ""
    clean = Channel(channel.kind, url, token, command, frozenset(channel.events) & frozenset(EVENTS),
                    bool(channel.enabled))
    if not clean.enabled and not (url or token or command):
        return clean
    if clean.kind == COMMAND:
        if "\0" in command:
            raise AlertError("The command holds a character a command cannot have.")
        args = split_command(command)
        if not args or not args[0]:
            raise AlertError("Enter the command.")
        if _PLACEHOLDER.search(args[0]):
            raise AlertError("The program itself cannot be a placeholder.")
        if _refuses_placeholders(args[0], args[1:]):
            raise AlertError(_PLACEHOLDER_REASON)
        return clean
    _check_url(clean.kind, url)
    if clean.kind == NTFY:
        # ntfy takes a message at /topic only, not at /topic/.
        parts = urlsplit(url)
        clean = replace(clean, url=urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", "")))
    if token and (len(token) > 512 or any(not 33 <= ord(c) <= 126 for c in token)):
        raise AlertError("The access token holds a space or another character a token cannot have.")
    return clean


# ---------------------------------------------------------------------- the words
def _clean_name(value) -> str:
    text = "".join(" " if unicodedata.category(c)[0] == "C" or unicodedata.category(c) in ("Zl", "Zp") else c
                   for c in str(value or "")[:500])
    text = " ".join(text.split())
    if len(text) > _NAME_LIMIT:
        text = text[:_NAME_LIMIT - 3].rstrip() + "..."
    return text or "A server"


def _node_type(value) -> str:
    """A node's class name; anything that reads like a path or a sentence is left out."""
    text = str(value or "").strip()
    named = re.fullmatch(r"[\w .:+()\[\]|&'-]{1,64}", text) and ". " not in text and len(text.split()) <= 6
    return text if named else ""


def _error_type(value) -> str:
    text = str(value or "").strip()
    return text if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,63}", text) else ""


def _number(value) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _duration(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} s"
    hours, minutes = divmod(seconds // 60, 60)
    if not hours:
        return f"{minutes} min"
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _discord_escape(text: str) -> str:
    return re.sub(r"([\\`*_~|>#\[\]()<:-])", r"\\\1", text)


def build_message(event: Event, held: int = 0) -> Message:
    """The words for an event, from its typed fields only."""
    kind = event.kind if event.kind in _TITLES else "test"
    server = _clean_name(event.server)
    jobs, failed, seconds, tries = (_number(v) for v in (event.jobs, event.failed, event.seconds, event.tries))
    node, error = _node_type(event.node_type), _error_type(event.error_type)
    code = event.exit_code if isinstance(event.exit_code, int) else None

    def words(quote: Callable[[str], str]) -> str:
        name = quote(server)
        if kind == CRASHED:
            text = f"{name} crashed (exit code {code})." if code is not None else f"{name} stopped unexpectedly."
        elif kind == GAVE_UP:
            text = (f"{name} was not restarted again after {tries} {'try' if tries == 1 else 'tries'}."
                    if tries else f"{name} was not restarted.")
        elif kind == NOT_RESPONDING:
            text = f"{name} is not answering. It may be loading a model, or stuck."
        elif kind == JOB_FAILED:
            what = ": ".join([quote(error)] if error else [])
            where = f" in {quote(node)}" if node else ""
            if failed > 1:
                text = f"{failed} jobs failed on {name}."
                if what or where:
                    text += f" The last one: {what or 'an error'}{where}."
            else:
                text = f"A job failed on {name}{': ' + what if what else ''}{where}."
        elif kind == QUEUE_FINISHED:
            parts = [f"{jobs} {'job' if jobs == 1 else 'jobs'}"]
            if failed:
                parts.append(f"{failed} failed")
            if seconds:
                parts.append(_duration(seconds))
            text = f"{name}: queue finished, {', '.join(parts)}."
        else:
            text = f"This is a test message from {APP_NAME}."
        if held > 0:
            text += (" 1 more alert was held back before this one." if held == 1
                     else f" {held} more alerts were held back before this one.")
        return text

    title, text = _TITLES[kind], words(lambda s: s)
    data = {"kind": kind, "server": server}
    if kind == QUEUE_FINISHED:
        data.update(jobs=jobs, failed=failed, seconds=seconds)
    elif kind == JOB_FAILED:
        data.update(node_type=node, error_type=error, failed=max(1, failed))
    elif kind == CRASHED:
        data.update(exit_code=code)
    elif kind == GAVE_UP:
        data.update(tries=tries)
    if held > 0:
        data.update(held_back=held)
    return Message(kind, title, text, f"**{title}**\n{words(_discord_escape)}"[:DISCORD_LIMIT], data,
                   str(event.server_id))


# ---------------------------------------------------------------------- sending over HTTP
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is never followed: the message and the token stay with the address you entered."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _request(channel: Channel, message: Message) -> urllib.request.Request:
    headers = {"User-Agent": f"RulZ-ComfyUI-Launcher/{__version__}"}
    if channel.kind == NTFY:
        body = message.text.encode("utf-8", "replace")
        headers.update({"Title": message.title, "Content-Type": "text/plain; charset=utf-8"})
        if channel.token:
            headers["Authorization"] = f"Bearer {channel.token}"
    else:
        if channel.kind == DISCORD:
            payload = {"content": message.discord_text, "allowed_mentions": {"parse": []}}
        else:
            payload = {"title": message.title, "text": message.text, "event": message.data}
        body = json.dumps(payload).encode("ascii")
        headers["Content-Type"] = "application/json"
    return urllib.request.Request(channel.url, data=body, headers=headers, method="POST")


def _retry_after(headers) -> float | None:
    value = headers.get("Retry-After") if headers else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


def _status_reason(code: int) -> str:
    if 300 <= code < 400:
        return f"The address answered {code}: it redirects elsewhere. Enter the address it points to."
    if code in (401, 403):
        return f"The address answered {code}: check the address and the access token."
    if code == 429:
        return "The address answered 429: too many messages for now."
    return f"The address answered {code}."


def _network_reason(error: BaseException) -> tuple[str, bool]:
    """(a plain reason, whether trying again can help). Never the error's own text, which may hold the URL."""
    cause = getattr(error, "reason", error)
    if isinstance(cause, ssl.SSLCertVerificationError):
        return "The server's certificate could not be verified.", False
    if isinstance(cause, ssl.SSLError):
        return "The secure connection failed.", True
    if isinstance(cause, socket.gaierror):
        return "The server name was not found.", True
    if isinstance(cause, TimeoutError):
        return "The address did not answer in time.", True
    if isinstance(cause, ConnectionRefusedError):
        return "Nothing answered at that address (the connection was refused).", True
    return "The address could not be reached.", True


def _noting(base: type, connected: list) -> type:
    """A connection class that notes when it stands: from then on the message may have arrived."""
    class Connection(base):
        def connect(self):
            super().connect()
            connected.append(True)
    return Connection


class _Http(urllib.request.HTTPHandler):
    def __init__(self, connected: list):
        super().__init__()
        self.connected = connected

    def http_open(self, request):
        return self.do_open(_noting(http.client.HTTPConnection, self.connected), request)


class _Https(urllib.request.HTTPSHandler):
    def __init__(self, connected: list):
        super().__init__()
        self.connected = connected

    def https_open(self, request):
        # no context of our own: http.client then verifies the certificate and the name
        return self.do_open(_noting(http.client.HTTPSConnection, self.connected), request)


@dataclass(frozen=True)
class _Outcome:
    reason: str = ""                # "" when sent
    maybe: bool = False             # not known whether it arrived: never sent again
    again: bool = False             # it certainly did not arrive, and another try can help
    after: float | None = None      # the server's Retry-After


def _post(channel: Channel, message: Message, timeout: float) -> _Outcome:
    """One try."""
    connected: list = []
    try:
        parts = urlsplit(channel.url)
        direct = parts.scheme == "http" or _is_local(parts.hostname or "")
        handlers = [urllib.request.ProxyHandler({} if direct else None), _NoRedirect(), _Http(connected)]
        if parts.scheme == "https":
            handlers.append(_Https(connected))
        opener = urllib.request.build_opener(*handlers)
        with opener.open(_request(channel, message), timeout=timeout):
            return _Outcome()
    except urllib.error.HTTPError as error:
        code, after = error.code, _retry_after(error.headers)
        error.close()
        # 429 and 503 say the message was not taken. Another server error can come after it was.
        return _Outcome(_status_reason(code), maybe=code >= 500 and code != 503, again=code in (429, 503),
                        after=after)
    except Exception as error:  # noqa: BLE001  (whatever it is, its text stays here)
        reason, again = _network_reason(error)
        if connected:
            if not isinstance(getattr(error, "reason", error), TimeoutError):
                reason = "The connection broke off before an answer came."
            return _Outcome(reason, maybe=True)
        return _Outcome(reason, again=again)


# ---------------------------------------------------------------------- your own command
def _command_env(message: Message, for_cmd: bool) -> dict:
    values = {"EVENT": message.kind, "TITLE": message.title, "MESSAGE": message.text,
              **{k.upper(): v for k, v in message.data.items() if k.upper() in _ENV_NAMES and k != "kind"}}
    env = scrubbed_environment(os.environ)     # without what the frozen launcher and its Qt set for themselves
    for name in _ENV_NAMES:
        value = values.get(name)
        value = "" if value is None else str(value)
        env[f"RULZ_ALERT_{name}"] = value.translate(_CMD_SAFE) if for_cmd else value
    names = ":".join(f"RULZ_ALERT_{name}" for name in _ENV_NAMES)       # so that they reach WSL too
    env["WSLENV"] = f"{env['WSLENV']}:{names}" if env.get("WSLENV") else names
    return env


class _Running:
    """A started command, which ``kill`` ends together with everything it started."""

    def __init__(self, args: list[str], env: dict):
        self.job = None
        self.killed = False
        options: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                         "stderr": subprocess.DEVNULL, "env": env}
        if sys.platform != "win32":
            self.process = subprocess.Popen(args, start_new_session=True, **options)
            return
        self.job = ServerJob()
        flags = _CREATE_NO_WINDOW | (_CREATE_SUSPENDED if self.job.active else 0)
        try:
            with bundle_dlls_cleared():
                self.process = subprocess.Popen(args, creationflags=flags, **options)
        except BaseException:
            self.job.close()
            raise
        if self.job.active:
            # Suspended until it is in the job, so nothing it starts can be outside.
            if not self.job.assign_handle(self.process._handle):
                self.job.close()
            if not resume_process(self.process._handle):
                self.kill()
                raise OSError("The command could not be resumed.")

    def others_running(self) -> bool:
        """Whether something the command started still runs (asked once its own process has ended)."""
        if self.killed:
            return False
        if sys.platform == "win32":
            if self.job is None or not self.job.active:
                return False
            members = self.job.members()
            for member in members:
                member.close()
            return bool(members)
        try:
            os.killpg(self.process.pid, 0)
        except OSError:
            return False
        return True

    def kill(self) -> None:
        self.killed = True
        try:
            if sys.platform == "win32":
                if self.job is not None and self.job.active:
                    self.job.terminate()
                self.process.kill()
            else:
                os.killpg(self.process.pid, signal.SIGKILL)
        except OSError:
            pass

    def close(self) -> None:
        if self.job is not None:
            self.job.close()


# ---------------------------------------------------------------------- the object the window owns
class _Lane:
    """What waits for one channel; its own thread sends it, in order."""

    def __init__(self):
        self.queue: collections.deque = collections.deque()
        self.dropped = 0            # did not fit: said with the next message of this channel
        self.retired = False        # the settings have changed: the thread ends


class Alerts:
    """See the module's text. ``path`` is ``secrets_path(config path)``. ``on_problem`` gets the server's id and
    one safe sentence when a message could not be sent. The other arguments are for tests."""

    def __init__(self, path: Path, on_problem: Callable[[str, str], None] | None = None, *,
                 clock: Callable[[], float] = time.monotonic, timeout: float = 10.0,
                 command_timeout: float = 30.0, retry_delays: tuple = (1.0, 4.0), max_retry_after: float = 30.0):
        self.path = Path(path)
        self.load_problem = ""          # why saved settings are not in use (the alerts are off then)
        self._on_problem = on_problem
        self._clock = clock
        self._timeout, self._command_timeout = timeout, command_timeout
        self._retry_delays, self._max_retry_after = tuple(retry_delays), max_retry_after
        self._lock = threading.Condition()
        self._closing = threading.Event()
        self._lanes: dict[Channel, _Lane] = {}
        self._workers: list[threading.Thread] = []
        self._tests: list[threading.Thread] = []
        self._running: set = set()
        self._ending = False                                  # close() has waited and ends the commands
        self._sent: collections.deque = collections.deque()   # times of the messages let through
        self._last: dict[tuple[str, str], float] = {}
        self._held = 0
        self._problems: dict[tuple[str, str, str], float] = {}   # when each was last reported
        self._channels: tuple[Channel, ...] = self._load()

    # -- settings ------------------------------------------------------------
    @property
    def channels(self) -> tuple[Channel, ...]:
        return self._channels

    def _load(self) -> tuple[Channel, ...]:
        """The saved channels. A missing or broken file means none, without an error."""
        try:
            if not self.path.is_file():
                return ()
            try:
                # It may have been copied, or its folder's rights changed.
                try_again(lambda: restrict_to_user(self.path))
            except OSError:
                self.load_problem = "The phone alert settings could not be made private, so they are not used."
                return ()
            raws = json.loads(try_again(self._read).decode("utf-8"))["channels"][:MAX_CHANNELS]
        except OSError:
            self.load_problem = ("The phone alert settings could not be read, so phone alerts are off. Start the "
                                 "launcher again once no other program uses the file.")
            return ()
        except Exception:  # noqa: BLE001
            self.load_problem = "The phone alert settings could not be read, so phone alerts are off."
            return ()
        found, skipped = [], False
        for raw in raws:
            try:
                texts = [raw.get(k, "") for k in ("kind", "url", "token", "command")]
                if not all(isinstance(t, str) for t in texts):
                    skipped = True
                    continue
                events = raw.get("events", list(EVENTS))
                found.append(validate(Channel(*texts, events=frozenset(e for e in events if isinstance(e, str)),
                                              enabled=raw.get("enabled") is True)))
            except Exception:  # noqa: BLE001
                skipped = True
        if skipped:
            self.load_problem = "Some saved phone alert settings could not be read and are not used."
        return tuple(found)

    def _read(self) -> bytes:
        with open(self.path, "rb") as handle:
            return handle.read(_FILE_LIMIT)

    def configure(self, channels: Iterable[Channel]) -> None:
        """Check and save the channels (none removes the file). Raises AlertError for a value that is not
        usable and OSError when the file cannot be written privately; nothing changes then. A saved file that
        could not be read is copied aside (``...unreadable-<time>``) before it is replaced."""
        channels = list(channels)
        if len(channels) > MAX_CHANNELS:
            raise AlertError(f"At most {MAX_CHANNELS} channels.")
        clean, problem = [], ""
        for number, channel in enumerate(channels, 1):
            try:
                clean.append(validate(channel))
            except AlertError as error:
                problem = f"Channel {number}: {error}" if len(channels) > 1 else str(error)
                break
        if problem:
            raise AlertError(problem)
        if self.load_problem and self.path.is_file():
            aside = self.path.with_name(f"{self.path.stem}.unreadable-{int(time.time())}.json")
            write_private_file(aside, self.path.read_bytes())
        if clean:
            data = {"version": 1, "channels": [
                {"kind": c.kind, "url": c.url, "token": c.token, "command": c.command,
                 "events": sorted(c.events), "enabled": c.enabled} for c in clean]}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_private_file(self.path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))
        else:
            self.path.unlink(missing_ok=True)
        with self._lock:
            self._channels = tuple(clean)
            for lane in self._lanes.values():    # what still waits was meant for the old settings
                lane.queue.clear()
                lane.retired = True
            self._lanes = {}
            self._problems.clear()
            self.load_problem = ""
            self._lock.notify_all()

    # -- sending -------------------------------------------------------------
    def wants(self, kind: str) -> bool:
        return any(c.enabled and kind in c.events for c in self._channels)

    def send(self, event: Event, adapt: Callable[[Channel], Event | None] | None = None) -> bool:
        """Queue a message for every channel that wants this kind of event. ``adapt(channel)`` gives what that
        channel is to hear, or None for nothing; the flood limits count one event all the same. True when
        queued. Never blocks on the network and never raises."""
        try:
            with self._lock:
                if self._closing.is_set() or event.kind not in EVENTS:
                    return False
                targets = [(c, adapt(c) if adapt else event) for c in self._channels
                           if c.enabled and event.kind in c.events]
                targets = [(c, told) for c, told in targets if told is not None]
                if not targets or not self._allow(event):
                    return False
                held, self._held = self._held, 0
                queued = False
                for channel, told in targets:
                    lane = self._lane(channel)
                    if len(lane.queue) >= QUEUE_SIZE:
                        lane.dropped += 1 + held
                        continue
                    lane.queue.append(build_message(told, held + lane.dropped))
                    lane.dropped, queued = 0, True
                self._lock.notify_all()
            return queued
        except Exception:  # noqa: BLE001  (an alert must never disturb what it is about)
            return False

    def _lane(self, channel: Channel) -> _Lane:
        lane = self._lanes.get(channel)
        if lane is None:
            lane = _Lane()
            worker = threading.Thread(target=self._work, args=(channel, lane), daemon=True, name="rulz-alerts")
            worker.start()
            self._lanes[channel] = lane
            self._workers = [t for t in self._workers if t.is_alive()] + [worker]
        return lane

    def _allow(self, event: Event) -> bool:
        """The flood limits. Counts what is held back."""
        now = self._clock()
        key = (event.kind, str(event.server_id or event.server))
        gap = NOT_RESPONDING_GAP if event.kind == NOT_RESPONDING else 0.0
        while self._sent and now - self._sent[0] >= WINDOW:
            self._sent.popleft()
        limit = WINDOW_LIMIT + (GAVE_UP_EXTRA if event.kind == GAVE_UP else 0)
        if (gap and key in self._last and now - self._last[key] < gap) or len(self._sent) >= limit:
            self._held += 1
            return False
        if gap:
            self._last[key] = now
        self._sent.append(now)
        return True

    def _work(self, channel: Channel, lane: _Lane) -> None:
        while True:
            with self._lock:
                while not lane.queue and not lane.retired and not self._closing.is_set():
                    self._lock.wait()
                if self._closing.is_set() or not lane.queue:
                    return
                message = lane.queue.popleft()
            outcome = self._deliver(channel, message, self._retry_delays)
            if outcome.reason:
                self._report(message.server_id, channel.kind, outcome)

    def _report(self, server_id: str, kind: str, outcome: _Outcome) -> None:
        now = self._clock()
        key = (server_id, kind, outcome.reason)
        with self._lock:
            last = self._problems.get(key)
            if self._on_problem is None or self._closing.is_set() or (last is not None and now - last < PROBLEM_GAP):
                return
            self._problems[key] = now
        how = "may not have been" if outcome.maybe else "was not"
        try:
            self._on_problem(server_id, f"Phone alert ({KINDS[kind]}) {how} sent: {outcome.reason}")
        except Exception:  # noqa: BLE001
            pass

    def _deliver(self, channel: Channel, message: Message, delays: tuple) -> _Outcome:
        """Send one message. Never raises."""
        try:
            if channel.kind == COMMAND:
                return self._run(channel, message)
            for attempt in range(len(delays) + 1):
                outcome = _post(channel, message, self._timeout)
                if not outcome.again or attempt == len(delays):
                    break
                after = outcome.after
                if after is not None and after > self._max_retry_after:
                    break
                if self._closing.wait(delays[attempt] if after is None else after):
                    break
            return outcome
        except Exception:  # noqa: BLE001
            return _Outcome("The message could not be sent.", maybe=True)

    def _run(self, channel: Channel, message: Message) -> _Outcome:
        args = split_command(channel.command)
        program = args[0]
        if not os.path.dirname(program):
            program = shutil.which(program) or ""
            if not os.path.isabs(program):       # never a program that merely lies in the current folder
                return _Outcome("The program was not found. Give its full path.")
        kind = _program_kind(program)
        if _refuses_placeholders(program, args[1:]):
            return _Outcome(_PLACEHOLDER_REASON)
        values = {"event": message.kind, "server": message.data["server"], "title": message.title,
                  "message": message.text}
        argv = [program] + [_PLACEHOLDER.sub(lambda m: values[m.group(1)], a) for a in args[1:]]
        try:
            running = _Running(argv, _command_env(message, kind == "cmd"))
        except FileNotFoundError:
            return _Outcome("The program was not found.")
        except (OSError, ValueError):
            return _Outcome("The command could not be started. A script needs its program in front of it.")
        with self._lock:
            self._running.add(running)
            if self._ending:
                running.kill()
        try:
            end = time.monotonic() + self._command_timeout
            limit = f"{self._command_timeout:g} seconds"
            try:
                code = running.process.wait(self._command_timeout)
            except subprocess.TimeoutExpired:
                running.kill()
                running.process.wait(5)
                return _Outcome(f"The command did not end within {limit} and was ended.", maybe=True)
            # What it started (a helper it did not wait for) gets the rest of the time.
            while running.others_running():
                if time.monotonic() >= end:
                    running.kill()
                    if not code:
                        return _Outcome(f"Something the command started still ran after {limit} and was ended.",
                                        maybe=True)
                    break
                time.sleep(_POLL)
            return _Outcome(f"The command ended with exit code {code}." if code else "")
        finally:
            with self._lock:
                self._running.discard(running)
                running.close()

    # -- test and close ------------------------------------------------------
    def test(self, channel: Channel, callback: Callable[[bool, str], None]) -> None:
        """Send one test message with these values (saved or not), without retries and limits. ``callback(ok,
        text)`` is called once from a background thread, unless the object is closed first."""
        def run() -> None:
            try:
                clean = validate(Channel(channel.kind, channel.url, channel.token, channel.command))
            except AlertError as error:
                reason = str(error)
            else:
                outcome = self._deliver(clean, build_message(Event("test", server="Test server")), ())
                reason = outcome.reason
                if reason and outcome.maybe:
                    reason += " The message may have arrived."
                if reason.endswith("exit code 1.") and _is_powershell(clean.command):
                    reason += _POWERSHELL_HINT
            if not self._closing.is_set():
                try:
                    callback(not reason, reason or "The test message was sent.")
                except Exception:  # noqa: BLE001
                    pass

        with self._lock:
            if self._closing.is_set():
                return
            thread = threading.Thread(target=run, daemon=True, name="rulz-alerts-test")
            self._tests = [t for t in self._tests if t.is_alive()] + [thread]
            thread.start()

    def close(self, wait: float = CLOSE_WAIT) -> None:
        """For the launcher's exit: drop what waits, give what is being sent ``wait`` seconds (for all channels
        together), then end running commands. The threads are daemons, so a server that never answers cannot
        keep the launcher alive."""
        with self._lock:
            self._closing.set()
            for lane in self._lanes.values():
                lane.queue.clear()
            threads = self._workers + self._tests
            self._lock.notify_all()
        end = time.monotonic() + wait
        for thread in threads:
            thread.join(max(0.0, end - time.monotonic()))
        with self._lock:
            self._ending = True
            for running in list(self._running):
                running.kill()
