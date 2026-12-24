"""The new UI's safety checks (docs/new-ui-contract.md: Token, Host and Origin checks, Local-only actions).

The token and Origin checks apply to /app and /api/v1 only. The Host check covers every route: ClassicGuard does it for
the classic page's (/classic, NiceGUI's own, /rz-*, /_rulz/*), and refuses another web site's requests to /rz-*. Light
to import: webui imports PROXY_HEADERS and is_local_viewer from here at import time.
"""
from __future__ import annotations

import contextlib
import ipaddress
import os
import secrets
import socket
import threading
import time
from collections import OrderedDict
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import PlainTextResponse

TOKEN_HEADER = "X-RulZ-Token"
TOKEN_LIMIT = 512  # tokens kept at most; the least recently used goes first
TOKEN_IDLE_SECONDS = 24 * 3600.0  # a token not used for this long is forgotten
ALLOWED_HOSTS_ENV = "RULZ_ALLOWED_HOSTS"  # more host names for the allow-list, comma-separated
LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")
HOST_REFUSED = ("Not an address this RulZ AI Trainer answers (Host check). Open it as http://localhost:<port> or by its "
                f"IP address, or add this name to the environment variable {ALLOWED_HOSTS_ENV} and restart it.")
CROSS_SITE_REFUSED = "Refused: another web site asked for this file. Open it from the RulZ AI Trainer's own page."
CLOSE_HOST = 4403  # the live connection's code for a refused Host or Origin (live.CLOSE_ORIGIN)
SAFE_METHODS = ("GET", "HEAD")  # every other method under /api/v1 needs the token

# a request that came through a proxy or a tunnel (it connects from 127.0.0.1 too) carries one of these; a browser
# opened on this machine, and the launcher's window, send none of them
PROXY_HEADERS = ("tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded", "x-forwarded-host",
                 "x-forwarded-proto", "cf-connecting-ip", "via")


def is_local_viewer(request) -> bool:
    """True when the page was opened on this machine. `tailscale serve` connects from 127.0.0.1 too, but adds the
    Tailscale-User-Login / X-Forwarded-For headers."""
    host = request.client.host if request.client else ""
    proxied = any(h in request.headers for h in PROXY_HEADERS)
    # (::ffff:127.0.0.1: the IPv4 loopback as a dual-stack socket reports it)
    return host in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1") and not proxied


class ApiError(Exception):
    """An answer the API gives instead of a result: {"error": code, "message": message} with the HTTP status (or the
    message as plain text when `plain`, for the pages under /app). api.mount registers its handler."""

    def __init__(self, status: int, code: str, message: str, plain: bool = False):
        super().__init__(message)
        self.status, self.code, self.message, self.plain = status, code, message, plain


# ---------------------------------------------------------------- local-only routes

LOCAL_ONLY_MESSAGE = "Only from a browser on this PC."
# (method, path) of every route that declares local_only: a test sends each one a proxied request and expects 403.
# Release 1 has none; each later route that only a browser on this PC may use registers here (register_local_only).
LOCAL_ONLY_ROUTES: list[tuple[str, str]] = []


def local_only(request: Request) -> None:
    """FastAPI dependency for a route that only a browser on this PC may use: renting, destroying, notification setup,
    the after-queue action, native folder dialogs (the same set as the classic page, no wider)."""
    if not is_local_viewer(request):
        raise ApiError(403, "local_only", LOCAL_ONLY_MESSAGE)


def register_local_only(method: str, path: str) -> None:
    entry = (method.upper(), path)
    if entry not in LOCAL_ONLY_ROUTES:
        LOCAL_ONLY_ROUTES.append(entry)


# ---------------------------------------------------------------- tokens


class TokenStore:
    """Per-page tokens, in memory only (a restart forgets them all). A token lives 24 h after its last use; at most
    512 are kept, the least recently used dropped first. Thread-safe: handlers run in the worker pool."""

    def __init__(self, limit: int = TOKEN_LIMIT, idle_seconds: float = TOKEN_IDLE_SECONDS, clock=time.monotonic):
        self.limit, self.idle_seconds, self.clock = int(limit), float(idle_seconds), clock
        self._tokens: OrderedDict[str, float] = OrderedDict()  # token -> last use, oldest first
        self._lock = threading.Lock()

    def issue(self) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            now = self.clock()
            self._expire(now)
            self._tokens[token] = now
            while len(self._tokens) > self.limit:
                self._tokens.popitem(last=False)
        return token

    def check(self, token) -> bool:
        """True for a token issued here and still alive; counts as a use (its 24 h start again)."""
        if not isinstance(token, str) or not token:
            return False
        with self._lock:
            now = self.clock()
            self._expire(now)
            if token not in self._tokens:
                return False
            self._tokens[token] = now
            self._tokens.move_to_end(token)
            return True

    def _expire(self, now: float) -> None:
        while self._tokens:
            oldest, used = next(iter(self._tokens.items()))
            if now - used < self.idle_seconds:
                break
            del self._tokens[oldest]

    def __len__(self) -> int:
        with self._lock:
            return len(self._tokens)


# ---------------------------------------------------------------- Host allow-list and WebSocket Origin


def split_host(value: str | None) -> tuple[str, int | None]:
    """("host", port or None) from a Host-style "host:port", "[v6]:port" or bare name; lower case, no trailing dot.
    ("", None) when there is nothing usable."""
    text = (value or "").strip()
    if not text:
        return "", None
    port: int | None = None
    if text.startswith("["):  # [v6] or [v6]:port
        end = text.find("]")
        if end < 0:
            return "", None
        host, rest = text[1:end], text[end + 1:]
        if rest.startswith(":") and rest[1:].isdigit():
            port = int(rest[1:])
        elif rest:
            return "", None
    elif text.count(":") == 1:
        host, _, tail = text.partition(":")
        if tail:
            if not tail.isdigit():
                return "", None
            port = int(tail)
    else:  # a name, or an IPv6 address without brackets
        host = text
    return host.lower().rstrip("."), port


def is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.split("%", 1)[0])  # (an IPv6 zone id, fe80::1%eth0)
    except ValueError:
        return False
    return True


def name_forms(name: str) -> set[str]:
    """A machine name as a browser may write it: the name, its first label, and <name>.local for both."""
    name = (name or "").strip().lower().rstrip(".")
    if not name:
        return set()
    if name.endswith(".local"):
        name = name[: -len(".local")]
    short = name.split(".")[0]
    forms = {n for n in (name, short, f"{short}.local", f"{name}.local") if n and not n.startswith(".")}
    for n in tuple(forms):  # (a browser sends a name with letters outside ASCII as xn--...)
        with contextlib.suppress(UnicodeError):
            forms.add(n.encode("idna").decode("ascii"))
    return forms


def machine_names() -> set[str]:
    """This machine's name and <name>.local, from socket.gethostname() alone (no DNS lookup, which can stall)."""
    try:
        return name_forms(socket.gethostname())
    except OSError:
        return set()


def extra_hosts(env=None) -> set[str]:
    """The names in RULZ_ALLOWED_HOSTS (comma-separated; a port given with one is ignored). Read at every check."""
    raw = (os.environ if env is None else env).get(ALLOWED_HOSTS_ENV) or ""
    return {split_host(part)[0] for part in raw.split(",") if split_host(part)[0]}


def tailscale_host(url: str | None) -> str | None:
    """The host name of the address `tailscale serve` published (webui.tailscale_serve returns it), or None. Taken from
    that address, so nothing here ever calls tailscale: a missing or slow tailscale cannot stop the server."""
    if not url:
        return None
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return None
    return host.lower().rstrip(".") if host else None


class HostPolicy:
    """Which Host headers the server answers (DNS rebinding): localhost, 127.0.0.1, [::1], any IP literal, this
    machine's name and <name>.local, the Tailscale name while `tailscale serve` is on, and RULZ_ALLOWED_HOSTS. The
    port is ignored. On a vast.ai instance (instance_mode) every host passes: the page is reached through vast.ai's
    portal under a name the instance does not know, and the token and the portal's login are the guard there."""

    def __init__(self, instance_mode: bool = False, names: set[str] | None = None, tailscale: str | None = None,
                 env=None):
        self.instance_mode = bool(instance_mode)
        given = machine_names() if names is None else set().union(*(name_forms(n) for n in names))
        self.names = {split_host(n)[0] for n in given} - {""}
        self.tailscale = split_host(tailscale)[0] or None
        self.env = env

    def allowed(self, host_header: str | None) -> bool:
        if self.instance_mode:
            return True
        host, _ = split_host(host_header)
        if not host:
            return False
        if host in LOOPBACK_NAMES or is_ip_literal(host) or host in self.names:
            return True
        if self.tailscale and host == self.tailscale:
            return True
        return host in extra_hosts(self.env)


class ClassicGuard:
    """ASGI middleware for the routes outside /app and /api/v1 (those answer a refused Host themselves), websockets
    included: without it a DNS-rebinding page gets the classic UI as a browser on this PC. It also refuses another web
    site's requests to /rz-*: some take a path, and on Windows looking up //host/share sends that host this PC's
    login. The policy is read at every request, so a name it learns later works at once."""

    def __init__(self, app, policy: HostPolicy):
        self.app, self.policy = app, policy

    async def __call__(self, scope, receive, send) -> None:
        refused = self.refusal(scope) if scope["type"] in ("http", "websocket") else None
        if refused is None:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": CLOSE_HOST, "reason": "Host check"})
        else:
            await PlainTextResponse(refused, status_code=403, headers={"Cache-Control": "no-store"})(scope, receive,
                                                                                                    send)

    def refusal(self, scope) -> str | None:
        path, headers = scope["path"], Headers(scope=scope)
        if any(path == p or path.startswith(p + "/") for p in ("/app", "/api/v1")):
            return None
        if not self.policy.allowed(headers.get("host")):
            return HOST_REFUSED
        # (no header: not a browser, or plain http on another address than localhost; "none": typed or a bookmark)
        if path.startswith("/rz-") and headers.get("sec-fetch-site") == "cross-site":
            return CROSS_SITE_REFUSED
        return None


def origin_allowed(origin: str | None, host: str | None, forwarded_host: str | None = None) -> bool:
    """A WebSocket's Origin must name the host and port the request was sent to: its Host header, or the
    X-Forwarded-Host a proxy added (its first entry). A missing port is the scheme's default. A browser always sends
    Origin with a WebSocket, so none (or "null") is refused."""
    if not origin or origin.strip() == "null":
        return False
    try:
        parts = urlsplit(origin.strip())
        o_host, o_port = parts.hostname, parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not o_host:
        return False
    default = 443 if parts.scheme == "https" else 80
    want = (o_host.lower().rstrip("."), o_port or default)
    candidates = [host, (forwarded_host or "").split(",")[0]]
    for candidate in candidates:
        name, port = split_host(candidate)
        if name and (name, port or default) == want:
            return True
    return False
