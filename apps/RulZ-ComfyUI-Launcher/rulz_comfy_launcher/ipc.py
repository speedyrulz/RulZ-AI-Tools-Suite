"""The launcher's local socket (a named pipe on Windows): "show your window" from a second launcher, and
commands from ``rcl``.

One connection carries one message. A control message is ``RCL1 `` + one JSON object + a newline; the reply is
one JSON line, then the launcher hangs up. Anything else keeps the old meaning of a connection: a second
launcher writes ``show`` (or nothing) and this one shows its window. So an old launcher that gets an ``RCL1``
line just shows its window and answers nothing, and an old second launcher still works with a new one.

Only the same Windows user can open the pipe (``UserAccessOption``). Reading never blocks the GUI thread: data
comes in through ``readyRead`` and a 2 s timer ends a connection that sends too little. The command itself may
block for a few seconds (the RAM check before a start); the client waits longer than that.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from . import control
from .pipename import MAX_LINE, PREFIX

READ_TIMEOUT_MS = 2000     # time for a connection to send its whole line (or the start of "show")
LINGER_MS = 5000           # time for a reply to be written before the connection is cut
MAX_CONNECTIONS = 16       # connections open at the same time; more are closed at once


def encode_reply(data: dict) -> bytes:
    """One reply line. ASCII only, so the client can decode it whatever its code page."""
    return (json.dumps(data, ensure_ascii=True) + "\n").encode("ascii")


class _Connection(QObject):
    """One client connection, from its first byte to the reply."""

    def __init__(self, owner: "ControlServer", socket: QLocalSocket):
        super().__init__(owner)
        self.owner = owner
        self.socket = socket
        # The connection owns its socket. Left as a child of the server, PySide keeps the socket's Python object
        # until the server itself goes: one for every command.
        socket.setParent(self)
        self.buffer = b""
        self.confirmed = False    # the first bytes were "RCL1 "
        self.done = False         # the message was handled (or refused); later bytes are ignored
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._on_timeout)
        socket.readyRead.connect(self._on_ready)
        socket.disconnected.connect(self._on_disconnected)
        self.timer.start(owner.read_timeout_ms)

    # -- events ---------------------------------------------------------------
    def _on_ready(self):
        if self.done:
            self.socket.read(MAX_LINE + 1)   # nothing more is wanted on this connection: dropped
            return
        self._pull()

    def _pull(self):
        """Read what has come in, never more than the line may still have (plus one byte, so a line that is
        too long is seen at once), and look at it. Never readAll(): another program of this user could send
        megabytes. Loops, because Qt signals readyRead only for new data."""
        while not self.done:
            room = MAX_LINE - len(self.buffer) + 1
            if room <= 0:
                self._drop()
                return
            data = bytes(self.socket.read(room).data())
            if not data:
                return
            self.buffer += data
            self._examine()

    def _on_timeout(self):
        if self.done:
            return
        if self.confirmed:
            self._drop()          # an RCL1 line that never ended: no reply
        else:
            self._show()          # sent nothing (or not "RCL1 "): the old meaning

    def _on_disconnected(self):
        if not self.done:
            if self.socket.bytesAvailable():
                self._pull()
            if not self.done:
                if self.confirmed:
                    self.done = True
                else:
                    self._show()  # a second launcher that wrote "show" (or nothing) and hung up
        self._release()

    # -- the message ------------------------------------------------------------
    def _examine(self):
        if not self.confirmed:
            head = self.buffer[:len(PREFIX)]
            if head != PREFIX[:len(head)]:
                self._show()
                return
            if len(head) < len(PREFIX):
                return            # wait for more
            self.confirmed = True
        end = self.buffer.find(b"\n")
        if end < 0:
            if len(self.buffer) >= MAX_LINE:
                self._drop()      # too long: closed without a reply
            return
        if end + 1 > MAX_LINE:
            self._drop()
            return
        self._run(self.buffer[len(PREFIX):end])

    def _run(self, payload: bytes):
        self.done = True
        self.timer.stop()   # the deadline covers receiving only; the command may take a few seconds
        try:
            request: Any = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            # RecursionError: deeply nested arrays or objects, which is not a ValueError.
            answer = control.usage("The message is not valid JSON.")
        else:
            try:
                answer = self.owner.handler(request)
            except Exception as exc:   # noqa: BLE001 - never an error dialog on this path
                answer = control.reply(control.NOT_AVAILABLE, f"The launcher could not run the command: {exc}")
        socket = self.socket
        if socket.state() != QLocalSocket.LocalSocketState.ConnectedState:
            return   # the client gave up meanwhile
        socket.write(encode_reply(answer))
        socket.flush()
        # A flushing hang-up: the reply is written first. The linger timer cuts a client that never reads.
        self.timer.timeout.disconnect(self._on_timeout)
        self.timer.timeout.connect(self._cut)
        self.timer.start(LINGER_MS)
        socket.disconnectFromServer()

    def _show(self):
        self.done = True
        self.timer.stop()
        if self.socket.state() == QLocalSocket.LocalSocketState.ConnectedState:
            self.socket.disconnectFromServer()
        self.owner.show_requested.emit()

    def _drop(self):
        self.done = True
        self.timer.stop()
        self.socket.abort()
        self._release()

    def _cut(self):
        # Not timeout.connect(socket.abort): PySide keeps a little memory for good for each such connect.
        self.socket.abort()

    def _release(self):
        if self.owner.forget(self):
            self.timer.stop()
            self.socket.deleteLater()
            self.deleteLater()


class ControlServer(QObject):
    """The launcher side of the local socket."""
    show_requested = Signal()

    def __init__(self, name: str, handler: Callable[[Any], dict], parent: QObject | None = None,
                 read_timeout_ms: int = READ_TIMEOUT_MS, max_connections: int = MAX_CONNECTIONS):
        super().__init__(parent)
        self.name = name
        self.handler = handler
        self.read_timeout_ms = read_timeout_ms
        self.max_connections = max_connections
        self._connections: list[_Connection] = []
        self._server = QLocalServer(self)
        # Only the user who runs the launcher may open the pipe (set before listen).
        self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self._server.newConnection.connect(self._on_new_connection)

    def listen(self) -> bool:
        QLocalServer.removeServer(self.name)   # a socket file left by a crash (not used on Windows)
        return self._server.listen(self.name)

    def error_string(self) -> str:
        return self._server.errorString()

    def is_listening(self) -> bool:
        return self._server.isListening()

    def close(self) -> None:
        """Stop listening and cut the connections that are still open."""
        self._server.close()
        for connection in list(self._connections):
            connection.done = True
            connection.socket.abort()
            connection._release()

    def open_connections(self) -> int:
        return len(self._connections)

    def forget(self, connection: _Connection) -> bool:
        if connection in self._connections:
            self._connections.remove(connection)
            return True
        return False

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
            socket.setReadBufferSize(MAX_LINE + 1)   # Qt never holds more unread bytes than one line
            connection = _Connection(self, socket)
            self._connections.append(connection)
            if socket.bytesAvailable():
                connection._on_ready()
