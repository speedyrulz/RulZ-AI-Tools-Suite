"""Carries out the steps of ``rescue.py`` against a real server, without ever blocking the window.

One request at a time, each with a limit on its time (all of it together) and size. No proxy, no redirects, and the
user's own server may have a self-signed certificate, as in ``comfyapi.py``.

A request that changes something is never sent twice. Qt up to 6.8 at least does that by itself when the
connection closes before the answer, also for a POST, and ComfyUI would then render the job twice. So the body
comes from a device that cannot be read again: Qt then reports an error instead. ``UNSENT`` is only reported when
nothing was read from it.
"""
from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import QIODevice, QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest

from .rescue import LOST, TOO_BIG, UNSENT, Answer, Event, Pause, Request


class _Once(QIODevice):
    """The body of a request, readable once from start to end."""

    def __init__(self, data: bytes, parent: QObject):
        super().__init__(parent)
        self._data = data
        self.taken = 0
        self.open(QIODevice.OpenModeFlag.ReadOnly | QIODevice.OpenModeFlag.Unbuffered)

    def isSequential(self) -> bool:
        return True

    def bytesAvailable(self) -> int:
        return len(self._data) - self.taken + super().bytesAvailable()

    def readData(self, size: int) -> bytes:
        chunk = self._data[self.taken:self.taken + size]
        self.taken += len(chunk)
        return chunk

    def writeData(self, _data) -> int:
        return -1


class RescueRunner(QObject):
    """Runs one flow of ``rescue.py`` against the server at ``url``.

    ``progress(Event)`` while it goes on, then ``finished(result)`` once: an ``Outcome``, or a ``Look`` for
    ``LookFirst``. Both come from the event loop, never from the constructor. ``cancel`` lets the flow end in good
    order (jobs that were taken off are put back) and ``finished`` still comes. ``drop`` ends it at once and nothing
    comes any more; what the file says is right at every moment. Call it when the launcher exits."""
    progress = Signal(object)
    finished = Signal(object)

    def __init__(self, url: str, flow, parent: QObject | None = None):
        super().__init__(parent)
        self._url = url.rstrip("/")
        self._flow = flow
        self._steps = flow.run()
        self._request: Request | None = None
        self._reply: QNetworkReply | None = None
        self._body: _Once | None = None
        self._over = False
        self._nam = QNetworkAccessManager(self)
        self._nam.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        self._timer = QTimer(self)         # the time limit of a request, or a pause
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timer)
        QTimer.singleShot(0, self, lambda: self._next(None))

    @property
    def over(self) -> bool:
        return self._over

    def cancel(self) -> None:
        self._flow.cancel()

    def drop(self) -> None:
        if not self._over:
            self._over = True
            self._timer.stop()
            self._forget_reply()
            self._steps.close()
            self.deleteLater()

    # -- steps ----------------------------------------------------------------
    def _next(self, value: Any) -> None:
        while not self._over:
            try:
                step = self._steps.send(value)
            except StopIteration as stop:
                self._finish(stop.value)
                return
            except Exception as exc:   # noqa: BLE001 - a mistake here must not leave the window waiting
                # Not the exception's text: it could hold something from a job.
                self._finish(self._flow.failed(f"Something went wrong in the launcher ({type(exc).__name__})."))
                return
            value = None
            if isinstance(step, Event):
                self.progress.emit(step)
            elif isinstance(step, Pause):
                self._timer.start(max(0, int(step.seconds * 1000)))
                return
            else:
                self._start(step)
                return

    def _finish(self, result) -> None:
        self._over = True
        self._timer.stop()
        self.finished.emit(result)
        self.deleteLater()

    def _on_timer(self) -> None:
        if self._request is None:
            self._next(None)               # the end of a pause
        else:
            self._done(Answer(error=LOST))

    # -- requests ---------------------------------------------------------------
    def _start(self, request: Request) -> None:
        self._request = request
        req = QNetworkRequest(QUrl.fromEncoded((self._url + request.path).encode("ascii")))
        req.setAttribute(QNetworkRequest.Attribute.CacheLoadControlAttribute,
                         QNetworkRequest.CacheLoadControl.AlwaysNetwork)
        req.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute,
                         QNetworkRequest.RedirectPolicy.ManualRedirectPolicy)
        req.setAttribute(QNetworkRequest.Attribute.Http2AllowedAttribute, False)
        req.setRawHeader(b"Accept-Encoding", b"identity")   # so the size limit is about what is really read
        if request.method == "GET":
            self._body = None
            reply = self._nam.get(req)
        else:
            data = json.dumps(request.body, separators=(",", ":")).encode("ascii")
            req.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
            req.setHeader(QNetworkRequest.KnownHeaders.ContentLengthHeader, len(data))
            req.setAttribute(QNetworkRequest.Attribute.DoNotBufferUploadDataAttribute, True)
            self._body = _Once(data, self)
            reply = self._nam.post(req, self._body)
        self._reply = reply
        if self._url.startswith("https:"):
            reply.sslErrors.connect(lambda _errors: reply.ignoreSslErrors())
        reply.downloadProgress.connect(self._on_progress)   # not a lambda that holds the reply: see comfyapi.py
        reply.finished.connect(lambda: self._on_reply(reply))
        self._timer.start(int(request.seconds * 1000))

    def _on_progress(self, got: int, total: int) -> None:
        if self.sender() is self._reply and max(got, total) > self._request.max_bytes:
            self._done(Answer(error=TOO_BIG))

    def _on_reply(self, reply: QNetworkReply) -> None:
        if reply is not self._reply:
            return                         # an answer nobody waits for any more
        code = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        error = reply.error()
        if code is None:
            refused = error == QNetworkReply.NetworkError.ConnectionRefusedError
            unsent = refused and (self._body is None or self._body.taken == 0)
            self._done(Answer(error=UNSENT if unsent else LOST))
            return
        raw = reply.readAll().data()
        length = reply.header(QNetworkRequest.KnownHeaders.ContentLengthHeader)
        broken = error in (QNetworkReply.NetworkError.RemoteHostClosedError,
                           QNetworkReply.NetworkError.ContentReSendError,
                           QNetworkReply.NetworkError.TemporaryNetworkFailureError,
                           QNetworkReply.NetworkError.UnknownNetworkError)
        if broken or (length is not None and len(raw) < int(length)):
            self._done(Answer(error=LOST))
            return
        try:
            data = json.loads(raw.decode("utf-8")) if raw else None
        except (ValueError, RecursionError):
            data = None
        self._done(Answer(int(code), data))

    def _done(self, answer: Answer) -> None:
        self._timer.stop()
        self._request = None
        self._forget_reply()
        # Not from inside the network reply's own signal: what follows may open a box (a nested event loop).
        QTimer.singleShot(0, self, lambda: self._next(answer))

    def _forget_reply(self) -> None:
        reply, self._reply = self._reply, None
        body, self._body = self._body, None
        if reply is not None:
            reply.finished.disconnect()    # an aborted reply still emits finished
            reply.abort()
            reply.deleteLater()
        if body is not None:
            body.deleteLater()
