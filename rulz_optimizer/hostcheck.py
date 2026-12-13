"""Host header check against DNS rebinding while the app listens on loopback only.

A web page on another site can point its own host name at 127.0.0.1 and then talk to this app from the browser. The
browser still sends that page's host name in the Host header, so every request (http and websocket) whose Host is not
a loopback name is refused. Starlette's TrustedHostMiddleware is not used: it lets duplicate Host
headers through and does not close websockets cleanly.
"""

from __future__ import annotations

import ipaddress
from typing import Any, Awaitable, Callable

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_BODY = b"Invalid Host header"

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]


def _bind_name(bind_host: str) -> str:
    """The bind address as a bare name: lower-case, without IPv6 brackets and one trailing dot."""
    v = (bind_host or "").strip().lower()
    if v.startswith("[") and v.endswith("]"):
        v = v[1:-1]
    if v.endswith("."):
        v = v[:-1]
    return v


def is_loopback(bind_host: str) -> bool:
    """True when the app listens on a loopback interface only: localhost, any 127.x.x.x, or ::1 (also as "[::1]")."""
    v = _bind_name(bind_host)
    if v == "localhost":
        return True
    try:
        return ipaddress.ip_address(v).is_loopback
    except ValueError:
        return False


def _port_ok(port: str) -> bool:
    return 0 < len(port) <= 5 and port.isascii() and port.isdigit()


def parse_host(value: str) -> str | None:
    """The host name of a Host header value, lower-case, without port and one trailing dot; None when malformed."""
    v = (value or "").strip().lower()
    if not v:
        return None
    if v.startswith("["):
        end = v.find("]")
        if end <= 1:
            return None
        host, rest = v[1:end], v[end + 1:]
        if rest and not (rest.startswith(":") and _port_ok(rest[1:])):
            return None
        if "[" in host or "]" in rest or ":" not in host:  # brackets are for IPv6 only: "[localhost]" is malformed
            return None
        return host
    if "[" in v or "]" in v or v.count(":") > 1:
        return None
    host, sep, port = v.partition(":")
    if sep and not _port_ok(port):
        return None
    if host.endswith("."):
        host = host[:-1]
    return host or None


class HostCheck:
    """Pure ASGI middleware: refuses http and websocket requests whose single Host header is not an allowed name."""

    def __init__(self, app: Callable[..., Awaitable[None]], allowed: frozenset[str] = LOOPBACK_HOSTS) -> None:
        self.app = app
        self.allowed = frozenset(allowed)

    def _host_ok(self, scope: Scope) -> bool:
        values = [v for k, v in scope.get("headers") or [] if k.lower() == b"host"]
        if len(values) != 1:
            return False
        host = parse_host(values[0].decode("latin-1"))
        return host is not None and host in self.allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope.get("type")
        if kind not in ("http", "websocket") or self._host_ok(scope):
            await self.app(scope, receive, send)
            return
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({
            "type": "http.response.start",
            "status": 400,
            "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                        (b"content-length", str(len(_BODY)).encode("ascii"))],
        })
        await send({"type": "http.response.body", "body": _BODY})


def install(app: Any, bind_host: str) -> bool:
    """Add the Host check to the app when it listens on loopback; True when added. The bind address itself (e.g.
    127.0.0.2) is allowed as a Host too, so the app stays reachable at the address it listens on."""
    if not is_loopback(bind_host):
        return False
    app.add_middleware(HostCheck, allowed=LOOPBACK_HOSTS | {_bind_name(bind_host)})
    return True
