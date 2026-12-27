"""The control service: a small HTTP service on 127.0.0.1 for programs on this PC (off by default).

    GET  /status                      the configurations and their state
    POST /start     {"name": "..."}   start one, with the "nobody is watching" checks
    POST /stop      {"name": "..."}   stop one
    POST /stop-all                    stop everything

Every request needs ``Authorization: Bearer <token>``. The token lives in its own file next to the config file
(``<config stem>.control-token``), never in the config, a log or an address. That file is readable by the
current Windows user only (privatefile.py); when that cannot be made so, the service stays off.

A web page open in a browser must not be able to drive it, so the parser is strict and refuses rather than
guesses: the ``Host`` header must name this service exactly (no DNS rebinding), any ``Origin`` header is refused,
no CORS header is ever sent, OPTIONS is not allowed, and one connection carries one request. It listens on
127.0.0.1 only and never moves to another port.

It runs in the GUI thread with ``QTcpServer``: data arrives through signals, nothing waits on a socket.
"""
from __future__ import annotations

import hmac
import json
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtNetwork import QAbstractSocket, QHostAddress, QTcpServer, QTcpSocket

from . import control
from .model import try_again
from .privatefile import PrivateFileError, restrict_to_user, write_private_file  # noqa: F401

MAX_HEAD = 8 * 1024          # request line and headers
MAX_BODY = 16 * 1024
READ_BUFFER = MAX_HEAD + MAX_BODY + 1   # Qt never holds more unread bytes of one connection than this
DEADLINE_MS = 5000           # time to send the whole request
LINGER_MS = 5000             # time for the response to be written before the connection is cut
MAX_CONNECTIONS = 8          # open at the same time; more are closed at once
FAIL_LIMIT = 5               # bad tokens within FAIL_WINDOW before each further one is answered slowly
FAIL_WINDOW = 60.0
FAIL_DELAY_MS = 1000

TOKEN_SUFFIX = ".control-token"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{32,256}")
_TCHAR_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_METHOD_RE = re.compile(r"[A-Z]{1,16}")

REASONS = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found",
           405: "Method Not Allowed", 408: "Request Timeout", 409: "Conflict", 411: "Length Required",
           413: "Content Too Large", 431: "Request Header Fields Too Large", 500: "Internal Server Error",
           503: "Service Unavailable"}
HTTP_FOR_CODE = {control.OK: 200, control.USAGE: 400, control.UNKNOWN_NAME: 404, control.REFUSED: 409,
                 control.NOT_AVAILABLE: 503}
ROUTES = {"/status": "GET", "/start": "POST", "/stop": "POST", "/stop-all": "POST"}


# ---------------------------------------------------------------------- token file
def token_path(config_path: Path) -> Path:
    """The token file of a config file: next to it, named after it, so each ``--config`` has its own."""
    return config_path.with_name(config_path.stem + TOKEN_SUFFIX)


def read_token(path: Path) -> str | None:
    """The saved token, or None when there is none (or the file does not hold a usable one). Raises OSError when
    the file is there but cannot be read now: that is no reason to make another token, which would shut out every
    program that has this one."""
    try:
        text = try_again(lambda: path.read_text(encoding="ascii")).strip()
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    return text if _TOKEN_RE.fullmatch(text) else None


def make_token() -> str:
    """A new random token, not saved anywhere yet."""
    return secrets.token_urlsafe(32)


def new_token(path: Path) -> str:
    """Make a new token and save it (replacing the old one) in a file only the current user can read.
    Raises OSError when it cannot be saved, and PrivateFileError (an OSError) when the file cannot be made
    private; the old file is left as it was then."""
    return save_token(path, make_token())


def save_token(path: Path, token: str) -> str:
    """Save ``token`` (replacing the old one) the way ``new_token`` does. Returns it."""
    if not _TOKEN_RE.fullmatch(token):
        raise ValueError("Not a usable token.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Private from the moment the temporary file exists, checked before it replaces the old token file, and
    # handled through one handle throughout (privatefile.write_private_file): a failure leaves the old token
    # file as it was, and nobody can swap the file between the steps.
    write_private_file(path, (token + "\n").encode("ascii"))
    return token


def ensure_token(path: Path) -> str:
    """The saved token, made the first time it is needed. A saved one is made private again each time (the
    file may have been copied or its folder's permissions changed): when that fails this raises
    PrivateFileError and the token must not be used. Raises another OSError when a saved one cannot be read, or
    a new one cannot be saved."""
    token = read_token(path)
    if token is None:
        return new_token(path)
    try_again(lambda: restrict_to_user(path))
    return token


# ---------------------------------------------------------------------- parsing
@dataclass
class Request:
    method: str
    target: str
    headers: dict[str, list[str]] = field(default_factory=dict)
    content_length: int = 0

    def header(self, name: str) -> str | None:
        values = self.headers.get(name)
        return values[0] if values else None


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def parse_head(head: bytes) -> Request:
    """The request line and headers (without the blank line). Raises HttpError for anything unusual."""
    if any(b > 126 or (b < 32 and b not in (9, 13, 10)) for b in head):
        raise HttpError(400, "The request has characters that are not allowed.")
    text = head.decode("ascii")
    lines = text.split("\r\n")
    if any("\r" in line or "\n" in line for line in lines):
        raise HttpError(400, "Lines must end with CRLF.")
    parts = lines[0].split(" ")
    if len(parts) != 3 or not _METHOD_RE.fullmatch(parts[0]) or not parts[1].startswith("/") \
            or parts[2] not in ("HTTP/1.1", "HTTP/1.0"):
        raise HttpError(400, "The request line is not valid.")
    request = Request(parts[0], parts[1])
    for line in lines[1:]:
        if not line or line[0] in " \t":
            raise HttpError(400, "A header line is not valid.")
        name, sep, value = line.partition(":")
        if not sep or not _TCHAR_RE.fullmatch(name):
            raise HttpError(400, "A header line is not valid.")
        request.headers.setdefault(name.lower(), []).append(value.strip(" \t"))
    if "transfer-encoding" in request.headers:
        raise HttpError(400, "Transfer-Encoding is not supported. Send a Content-Length.")
    for once in ("host", "content-length", "authorization", "origin"):
        if len(request.headers.get(once, [])) > 1:
            raise HttpError(400, f"The {once} header is sent more than once.")
    length = request.header("content-length")
    if length is not None:
        if not length.isdigit() or not length.isascii() or len(length) > 9:
            raise HttpError(400, "Content-Length is not valid.")
        request.content_length = int(length)
    if request.method == "POST" and length is None:
        raise HttpError(411, "A POST needs a Content-Length.")
    if request.content_length > MAX_BODY:
        raise HttpError(413, "The body is too large.")
    if request.method != "POST" and request.content_length:
        raise HttpError(400, "Only a POST may have a body.")
    return request


def response_bytes(status: int, data: dict, extra: dict[str, str] | None = None) -> bytes:
    body = (json.dumps(data, ensure_ascii=True) + "\n").encode("ascii")
    headers = {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(body)),
               "Connection": "close", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    headers.update(extra or {})
    head = f"HTTP/1.1 {status} {REASONS.get(status, 'Error')}\r\n"
    head += "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    return head.encode("ascii") + b"\r\n" + body


def _error_body(message: str, code: int = control.USAGE) -> dict:
    return control.reply(code, message)


def command_for(method: str, path: str, body: bytes) -> dict:
    """The control request for a route and its body. Raises HttpError for a bad body."""
    if path == "/status":
        return {"cmd": "status"}
    data: Any = {}
    if body.strip():
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            # RecursionError: deeply nested arrays or objects ("[[[[..."), which is not a ValueError.
            raise HttpError(400, "The body is not valid JSON.") from None
    if not isinstance(data, dict):
        raise HttpError(400, "The body must be a JSON object.")
    if path == "/stop-all":
        if data:
            raise HttpError(400, "/stop-all takes no fields.")
        return {"cmd": "stop-all"}
    unknown = sorted(str(k) for k in data if k != "name")
    if unknown:
        raise HttpError(400, f"Unknown field: {', '.join(unknown)}.")
    return {"cmd": path.lstrip("/"), "name": data.get("name")}


# ---------------------------------------------------------------------- the service
class _HttpConnection(QObject):
    def __init__(self, owner: "HttpControlService", socket: QTcpSocket):
        super().__init__(owner)
        self.owner = owner
        self.socket = socket
        # The connection owns its socket. Left as a child of the server, PySide keeps the socket's Python object
        # until the server itself goes: one for every command.
        socket.setParent(self)
        self.buffer = b""
        self.request: Request | None = None
        self.body_start = 0
        self.done = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._on_deadline)
        socket.readyRead.connect(self._on_ready)
        socket.disconnected.connect(self._release)
        self.timer.start(owner.deadline_ms)

    def _allowance(self) -> int:
        """How many more bytes this request may still have: the rest of the head, then the rest of the body.
        One more is read than allowed, so a request that goes over is seen at once."""
        if self.request is None:
            return MAX_HEAD - len(self.buffer) + 1
        return self.body_start + self.request.content_length - len(self.buffer) + 1

    def _on_ready(self):
        # Never readAll() into the buffer: a local program could send megabytes before any check runs. Only
        # the allowance is kept. Loop, because Qt signals readyRead only for new data. Qt's own read buffer
        # is capped (READ_BUFFER), so whatever is read is bounded too.
        if self.done:
            self.socket.read(READ_BUFFER)   # dropped; lets a client that sends too much still get its answer
            return
        while not self.done:
            room = self._allowance()
            if room <= 0:
                break
            data = bytes(self.socket.read(room).data())
            if not data:
                break
            self.buffer += data
            try:
                self._examine()
            except HttpError as exc:
                self.respond(exc.status, _error_body(exc.message))

    def _on_deadline(self):
        if not self.done:
            self.respond(408, _error_body("The request was not complete in time."))

    def _examine(self):
        if self.request is None:
            end = self.buffer.find(b"\r\n\r\n")
            if end < 0:
                if len(self.buffer) > MAX_HEAD:
                    raise HttpError(431, "The request headers are too large.")
                return
            if end + 4 > MAX_HEAD:
                raise HttpError(431, "The request headers are too large.")
            self.request = parse_head(self.buffer[:end])
            self.body_start = end + 4
            if not self.owner.check_request(self, self.request):
                return   # answered (or answered later, after a bad token)
        request = self.request
        if len(self.buffer) - self.body_start < request.content_length:
            return       # more body to come
        body = self.buffer[self.body_start:self.body_start + request.content_length]
        self.done = True
        self.timer.stop()   # the deadline covers receiving only; a start may take a few seconds
        status, data = self.owner.run(request, body)
        self.respond(status, data)

    def respond(self, status: int, data: dict, extra: dict[str, str] | None = None):
        self.done = True
        self.timer.stop()
        socket = self.socket
        if socket.state() != QAbstractSocket.SocketState.ConnectedState:
            self._release()
            return
        socket.write(response_bytes(status, data, extra))
        socket.flush()
        # A flushing close; the linger timer cuts a client that never reads its answer.
        self.timer.timeout.disconnect()
        self.timer.timeout.connect(self._cut)
        self.timer.start(LINGER_MS)
        socket.disconnectFromHost()

    def hold(self):
        """Stop the deadline: the answer comes later (a slowed-down refusal)."""
        self.done = True
        self.timer.stop()

    def _cut(self):
        # Not timeout.connect(socket.abort): PySide keeps a little memory for good for each such connect.
        self.socket.abort()

    def _release(self):
        if self.owner.forget(self):
            self.timer.stop()
            self.socket.deleteLater()
            self.deleteLater()


class HttpControlService(QObject):
    """The HTTP control service. ``handler`` runs a control request (see control.py) and returns its reply."""
    state_changed = Signal()

    def __init__(self, handler: Callable[[dict], dict], parent: QObject | None = None,
                 clock: Callable[[], float] = time.monotonic, deadline_ms: int = DEADLINE_MS,
                 max_connections: int = MAX_CONNECTIONS, fail_delay_ms: int = FAIL_DELAY_MS):
        super().__init__(parent)
        self.handler = handler
        self.deadline_ms = deadline_ms
        self.max_connections = max_connections
        self.fail_delay_ms = fail_delay_ms
        self._clock = clock
        self._token = ""
        self._failures: deque[float] = deque(maxlen=100)
        self._connections: list[_HttpConnection] = []
        self._server = QTcpServer(self)
        self._server.newConnection.connect(self._on_new_connection)
        self._wanted_port = 0
        self._error = ""
        self._off_reason = ""

    # -- control --------------------------------------------------------------
    def set_token(self, token: str) -> None:
        self._token = token or ""

    @property
    def token(self) -> str:
        """The token requests are checked against now."""
        return self._token

    def start(self, port: int) -> bool:
        """Listen on 127.0.0.1:port. False (and ``error``) when that port cannot be used; no other port
        is tried."""
        self.stop(notify=False)
        self._wanted_port = int(port)
        self._error = ""
        if not self._server.listen(QHostAddress(QHostAddress.SpecialAddress.LocalHost), int(port)):
            self._error = self._server.errorString() or "The port could not be used."
        self.state_changed.emit()
        return not self._error

    def fail(self, reason: str) -> None:
        """Stay off for a reason other than the port (the token file could not be made private): stopped,
        and ``state_text`` / ``error`` say why until the next start or stop."""
        self.stop(notify=False)
        self._error = ""
        self._off_reason = reason
        self.state_changed.emit()

    def stop(self, notify: bool = True) -> None:
        was = self._server.isListening()
        self._server.close()
        self._error = ""
        self._off_reason = ""
        for connection in list(self._connections):
            connection.socket.abort()
            connection._release()
        if notify and was:
            self.state_changed.emit()

    def is_listening(self) -> bool:
        return self._server.isListening()

    @property
    def port(self) -> int:
        return int(self._server.serverPort()) if self._server.isListening() else self._wanted_port

    @property
    def error(self) -> str:
        return self._error or self._off_reason

    def state_text(self) -> str:
        if self.is_listening():
            return f"Listening on 127.0.0.1:{self.port}"
        if self._off_reason:
            return f"Off: {self._off_reason}"
        if self._error:
            return f"Not listening: 127.0.0.1:{self._wanted_port} could not be used ({self._error})"
        return "Off"

    def open_connections(self) -> int:
        return len(self._connections)

    def forget(self, connection: _HttpConnection) -> bool:
        if connection in self._connections:
            self._connections.remove(connection)
            return True
        return False

    # -- requests -------------------------------------------------------------
    def _on_new_connection(self):
        while self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()
            if socket is None:
                break
            if len(self._connections) >= self.max_connections:
                socket.abort()
                socket.setParent(None)   # else the server keeps its Python object (see the connection)
                socket.deleteLater()
                continue
            socket.setReadBufferSize(READ_BUFFER)
            connection = _HttpConnection(self, socket)
            self._connections.append(connection)
            if socket.bytesAvailable():
                connection._on_ready()

    def check_request(self, connection: _HttpConnection, request: Request) -> bool:
        """The checks made as soon as the headers are in, in this order: Host, Origin, method, token.
        Answers the connection and returns False when one fails."""
        port = self.port
        host = (request.header("host") or "").lower()
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            connection.respond(403, _error_body("The Host header must be 127.0.0.1:<port> or localhost:<port>."))
            return False
        if "origin" in request.headers:
            connection.respond(403, _error_body("Requests from web pages are not accepted."))
            return False
        if request.method not in ("GET", "POST"):
            connection.respond(405, _error_body("Only GET and POST are accepted."), {"Allow": "GET, POST"})
            return False
        if not self._token_ok(request.header("authorization")):
            body = _error_body("A valid token is needed: Authorization: Bearer <token>.")
            extra = {"WWW-Authenticate": "Bearer"}
            if request.header("authorization") is not None and self._note_failure():
                connection.hold()
                QTimer.singleShot(self.fail_delay_ms, connection,
                                  lambda: connection.respond(401, body, extra))
            else:
                connection.respond(401, body, extra)
            return False
        return True

    def _token_ok(self, value: str | None) -> bool:
        if not value or not self._token:
            return False
        scheme, _sep, given = value.partition(" ")
        if scheme.lower() != "bearer" or not given or " " in given:
            return False
        return hmac.compare_digest(given.encode("utf-8"), self._token.encode("utf-8"))

    def _note_failure(self) -> bool:
        """Count a bad token. True when this one comes after FAIL_LIMIT others within FAIL_WINDOW and must
        be answered slowly."""
        now = self._clock()
        while self._failures and now - self._failures[0] >= FAIL_WINDOW:
            self._failures.popleft()
        slow = len(self._failures) >= FAIL_LIMIT
        self._failures.append(now)
        return slow

    def run(self, request: Request, body: bytes) -> tuple[int, dict]:
        """Route a checked request. Returns (HTTP status, JSON body)."""
        path = request.target
        allowed = ROUTES.get(path)
        if allowed is None:
            return 404, _error_body("Unknown address. Use /status, /start, /stop or /stop-all.")
        if request.method != allowed:
            return 405, _error_body(f"{path} needs {allowed}.")
        try:
            command = command_for(request.method, path, body)
        except HttpError as exc:
            return exc.status, _error_body(exc.message)
        try:
            answer = self.handler(command)
        except Exception as exc:   # noqa: BLE001 - never an error dialog on this path
            answer = control.reply(control.NOT_AVAILABLE, f"The launcher could not run the command: {exc}")
        return HTTP_FOR_CODE.get(answer.get("code"), 500), answer
