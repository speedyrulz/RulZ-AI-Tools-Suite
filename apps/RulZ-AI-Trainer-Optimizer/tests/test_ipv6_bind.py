"""Listening on IPv6 (--host ::1 or [::1]): the port check, the already-running ping and the server must all use IPv6."""

from __future__ import annotations

import http.client
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rulz_optimizer import main as m

APP = Path(__file__).resolve().parents[1]


def _kill_tree(proc):
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _ipv6_ok() -> bool:
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


needs_ipv6 = pytest.mark.skipif(not _ipv6_ok(), reason="no IPv6 loopback on this machine")


@pytest.mark.parametrize("raw, bare", [
    ("[::1]", "::1"), ("::1", "::1"), (" [::1] ", "::1"), ("127.0.0.1", "127.0.0.1"), ("localhost", "localhost"),
    ("0.0.0.0", "0.0.0.0"), ("[::]", "::"),
])
def test_bare_host(raw, bare):
    assert m._bare_host(raw) == bare


def test_local_url():
    assert m._local_url("::1", 8775) == "http://[::1]:8775"
    assert m._local_url("::", 8775, "localhost") == "http://[::1]:8775"
    assert m._local_url("127.0.0.1", 8775) == "http://127.0.0.1:8775"
    assert m._local_url("127.0.0.1", 8775, "localhost") == "http://localhost:8775"
    assert m._local_url("0.0.0.0", 8775, "localhost") == "http://localhost:8775"
    # a specific address is reached on itself, not on loopback
    assert m._local_url("fe80::1%eth0", 8775) == "http://[fe80::1%25eth0]:8775"
    assert m._local_url("2001:db8::5", 8775, "localhost") == "http://[2001:db8::5]:8775"
    assert m._local_url("192.168.1.5", 8775, "localhost") == "http://192.168.1.5:8775"
    assert m._local_url("127.0.0.2", 8775, "localhost") == "http://127.0.0.2:8775"


@needs_ipv6
def test_port_free_ignores_an_ipv4_listener():
    """The server's IPv6 socket is IPv6-only, so a port taken on IPv4 only is still free for '::'."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s4:
        s4.bind(("0.0.0.0", 0))
        s4.listen()
        port = s4.getsockname()[1]
        assert m._port_free("::", port) is True


@needs_ipv6
def test_port_free_on_ipv6():
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
        s.bind(("::1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert m._port_free("::1", busy) is False
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
        s.bind(("::1", 0))
        free = s.getsockname()[1]
    assert m._port_free("::1", free) is True  # the old AF_INET-only check said False for every IPv6 port


def _free_port6() -> int:
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
        s.bind(("::1", 0))
        return s.getsockname()[1]


def _get6(port, path, host):
    conn = http.client.HTTPConnection("::1", port, timeout=30)  # the first page render is slow on a busy runner
    try:
        conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host)
        conn.endheaders()
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


@needs_ipv6
def test_end_to_end_ipv6_bind(tmp_path):
    """--host [::1] starts on that port (not a fallback), answers over IPv6 and keeps the Host check."""
    port = _free_port6()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "NICEGUI_"))}
    env.update(RULZ_OPT_CONFIG_DIR=str(tmp_path / "config"), CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1")
    log_path = tmp_path / "server.log"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "rulz_optimizer.main", "--no-browser", "--host", "[::1]", "--port", str(port)],
            cwd=str(APP), env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            deadline = time.monotonic() + 60
            while True:
                if proc.poll() is not None:
                    pytest.fail(f"the app exited early: {log_path.read_text(errors='replace')[-800:]}")
                try:
                    if _get6(port, m.PING_PATH, f"[::1]:{port}")[0] == 200:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                if time.monotonic() > deadline:
                    pytest.fail(f"the app did not answer on [::1]:{port} within 60 s: "
                                f"{log_path.read_text(errors='replace')[-800:]}")
                time.sleep(0.3)
            assert _get6(port, "/", f"[::1]:{port}")[0] == 200
            assert _get6(port, "/", "evil.com")[0] == 400
            assert m._already_running(port, "::1") is True
        finally:
            _kill_tree(proc)
    text = log_path.read_text(errors="replace")
    assert "is busy" not in text and f"[::1]:{port}" in text
