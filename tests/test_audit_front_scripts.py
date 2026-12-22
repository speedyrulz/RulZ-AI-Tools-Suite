"""Regression tests for the start-up and install scripts (audit 2026-12-22): rulz_tray.py's port check, install.sh,
scripts/vast/download_models.sh."""
import os
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import rulz_tray  # noqa: E402

linux_only = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="a bash script")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_tray_never_asks_a_proxy_about_its_own_port(monkeypatch):
    class Proxy(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(502)
            self.end_headers()

        def log_message(self, *_a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr("urllib.request._opener", None)  # (urlopen keeps the proxies of its first call)
    try:
        assert rulz_tray.http_answers(rulz_tray.local_url(free_port(), rulz_tray.STATUS_PATH)) is False
    finally:
        srv.shutdown()
        srv.server_close()
        monkeypatch.setattr("urllib.request._opener", None)


def test_a_port_held_by_a_server_that_is_not_http_counts_as_in_use():
    with socket.socket() as lst:
        lst.bind(("127.0.0.1", 0))
        lst.listen()

        def serve():
            c, _ = lst.accept()
            with c:
                c.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")
                c.recv(1000)

        threading.Thread(target=serve, daemon=True).start()
        assert rulz_tray.http_answers(rulz_tray.local_url(lst.getsockname()[1])) is True
